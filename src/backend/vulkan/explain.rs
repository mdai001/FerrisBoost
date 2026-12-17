//! Vulkan quadrature TreeSHAP and Saabas. The session owns one immutable
//! model per selected device. Each device processes a contiguous row shard
//! with a bounded workspace shared across all batches of that shard.
use super::gpu::{select, Buffer, Command, Gpu, Info, Program};
use crate::explain::{branch_weight, fill_node_means, rule_values, Explainer, Kind};
use crate::tree::Model;
use anyhow::{ensure, Context, Result};
use bytemuck::{cast_slice, cast_slice_mut};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const SHADER: &[u8] = include_bytes!("shaders/explain.spv");
const LANES: usize = 64;
const NODE: usize = 12;
const FRAME: usize = 19;
const MAX_BATCH_BYTES: usize = 256 << 20;

fn index(n: usize) -> Result<u32> {
    u32::try_from(n).context("Vulkan SHAP exceeds u32 indexing")
}

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).context("Vulkan SHAP size overflow")
}

struct Layout {
    features: usize,
    groups: usize,
    trees: usize,
    kind: Kind,
    // Words per (row, group) for output and scratch respectively.
    width: usize,
    scratch: usize,
}

impl Layout {
    fn pack(model: &Model, upto: usize, kind: Kind) -> Result<(Self, Vec<u32>)> {
        let trees = upto.min(model.trees.len());
        let features = model.n_features;
        let groups = model.num_outputs();
        ensure!(features > 0 && groups > 0, "Invalid Vulkan SHAP dimensions");
        let nc = features.checked_add(1).context("SHAP feature overflow")?;
        let width = match kind {
            Kind::Contribs { .. } => nc,
            Kind::Interactions => product(nc, nc)?,
            Kind::Leaf => anyhow::bail!("Use Vulkan leaf prediction for leaf indices"),
        };
        let approx = matches!(kind, Kind::Contribs { approx: true });
        let mut words = rule_values().map(f32::to_bits).to_vec();
        words.extend([index(features)?, index(groups)?, index(trees)?]);
        let table = words.len();
        let end = table
            .checked_add(product(3, trees)?)
            .context("SHAP tree table overflow")?;
        index(end)?;
        words.resize(end, 0);
        let mut scratch = 1;
        for (t, tree) in model.trees[..trees].iter().enumerate() {
            let nodes = &tree.nodes;
            ensure!(!nodes.is_empty(), "Vulkan SHAP tree {t} is empty");
            let root = words.len();
            let end = root
                .checked_add(product(NODE, nodes.len())?)
                .context("SHAP node overflow")?;
            index(end)?;
            words.resize(end, 0);

            // Left-first preorder keeps the live ancestor features in path.
            // Store parent addresses and previous split levels so the shader
            // can unwind repeated features without a per-feature path table.
            let mut seen = vec![false; nodes.len()];
            let mut pending = vec![(0usize, 0usize, 0u32, 1.0f32, 1.0f32)];
            let mut path = Vec::new();
            let mut slots = HashMap::new();
            let mut unique = Vec::new();
            let mut levels = 0;
            while let Some((i, depth, parent, weight, prob)) = pending.pop() {
                ensure!(!seen[i], "Vulkan SHAP tree {t} revisits node {i}");
                seen[i] = true;
                levels = levels.max(depth + 1);
                path.truncate(depth);
                let n = &nodes[i];
                let at = root + i * NODE;
                words[at + 4] = u32::from(n.is_leaf)
                    | (u32::from(n.default_left) << 1)
                    | (u32::from(n.cats.is_some()) << 2);
                words[at + 8] = weight.to_bits();
                words[at + 9] = parent;
                if n.is_leaf {
                    // The product of cover fractions is independent of the row.
                    words[at + 5] = (prob * n.leaf_value).to_bits();
                    continue;
                }
                ensure!(
                    (n.feat as usize) < features,
                    "Invalid SHAP split feature in tree {t}"
                );
                words[at] = n.feat;
                words[at + 1] = n.split_cond.to_bits();
                for (offset, child) in [(3, n.right), (2, n.left)] {
                    let j = child as usize;
                    ensure!(j < nodes.len(), "Invalid SHAP child in tree {t}");
                    words[at + offset] = index(root + j * NODE)?;
                    let w = branch_weight(nodes[j].sum_hess, n.sum_hess);
                    pending.push((j, depth + 1, index(at)?, w, prob * w));
                }
                if let Some(cats) = &n.cats {
                    words[at + 6] = index(words.len())?;
                    words[at + 7] = index(cats.len())?;
                    words.extend_from_slice(cats);
                }
                if let Some(prev) = path.iter().rposition(|&f| f == n.feat) {
                    words[at + 10] = index(prev + 1)?;
                }
                path.push(n.feat);
                if kind != Kind::Interactions {
                    words[at + 11] = *slots.entry(n.feat).or_insert_with(|| {
                        unique.push(n.feat);
                        (unique.len() - 1) as u32
                    });
                }
            }
            if approx {
                let mut means = vec![0.0; nodes.len()];
                fill_node_means(nodes, 0, &mut means);
                for (i, mean) in means.into_iter().enumerate() {
                    words[root + i * NODE + 5] = mean.to_bits();
                }
            }
            let frames = if approx { 0 } else { product(levels, FRAME)? };
            scratch = scratch.max(
                frames
                    .checked_add(unique.len())
                    .context("SHAP stack overflow")?,
            );
            let entry = [index(root)?, index(words.len())?, index(unique.len())?];
            words[table + t * 3..table + t * 3 + 3].copy_from_slice(&entry);
            words.extend(unique);
        }
        index(words.len())?;
        Ok((
            Self {
                features,
                groups,
                trees,
                kind,
                width,
                scratch,
            },
            words,
        ))
    }

    fn header(&self) -> usize {
        4 + self.groups
    }
}

struct Queue {
    gpu: Arc<Gpu>,
    model: Buffer,
    clear: Program,
    explain: Program,
    finish: Option<(Program, Program)>,
    capacity: usize,
}

impl Queue {
    fn new(info: Info, layout: &Layout, words: &[u32]) -> Result<Self> {
        let gpu = Gpu::prediction(info)?;
        ensure!(
            gpu.max_threads >= LANES && gpu.supports_storage_bindings(4),
            "Vulkan SHAP requires 64 lanes and four storage buffers"
        );
        let bytes: &[u8] = cast_slice(words);
        ensure!(
            bytes.len() <= gpu.max_range,
            "Vulkan SHAP model exceeds maxStorageBufferRange"
        );
        let model = gpu.buffer(bytes.len(), true, false)?;
        model.write(0, bytes)?;

        // Reserve a full row of margins even for a broadcast bias. Bound
        // each descriptor, the aggregate live allocation and the pair grid.
        let limit = gpu.max_range / 4;
        let header = layout.header();
        ensure!(
            layout.width <= limit,
            "One Vulkan SHAP row exceeds maxStorageBufferRange ({} values per group)",
            layout.width
        );
        let input = layout
            .features
            .checked_add(layout.groups)
            .context("SHAP input overflow")?;
        let output = product(layout.width, layout.groups)?;
        let scratch = product(layout.scratch, layout.groups)?;
        let stride = input
            .checked_add(output)
            .and_then(|s| s.checked_add(scratch))
            .context("Vulkan SHAP row size overflow")?;
        let budget = gpu.spare_bytes().min(MAX_BATCH_BYTES) / 4;
        let capacity = (budget.saturating_sub(header) / stride)
            .min(limit.saturating_sub(header) / input)
            .min(limit / output)
            .min(limit / scratch)
            .min((gpu.grid[0] as usize).saturating_mul(LANES) / layout.groups);
        ensure!(capacity > 0,
            "One Vulkan SHAP row cannot fit the device limits or batch budget ({output} output values)");
        let program = |name: &str| gpu.program(SHADER, name, 4);
        let clear = program("clear_output")?;
        let explain = program(match layout.kind {
            Kind::Contribs { approx: true } => "approximate",
            Kind::Contribs { approx: false } => "contributions",
            Kind::Interactions => "interactions",
            Kind::Leaf => unreachable!(),
        })?;
        let finish = if layout.kind == Kind::Interactions {
            Some((program("symmetrize")?, program("diagonal")?))
        } else {
            None
        };
        Ok(Self {
            gpu,
            model,
            clear,
            explain,
            finish,
            capacity,
        })
    }

    fn run(
        &self,
        layout: &Layout,
        ex: &Explainer<'_>,
        data: &[f32],
        margin: Option<&[f32]>,
        out: &mut [f32],
    ) -> Result<()> {
        let k = layout.groups;
        let nf = layout.features;
        let width = layout.width * k;
        let rows = out.len() / width;
        let capacity = self.capacity.min(rows);
        let header = layout.header();
        let input = self
            .gpu
            .buffer(4 * (header + capacity * (nf + k)), false, false)?;
        let scratch = self
            .gpu
            .buffer(4 * capacity * k * layout.scratch, true, false)?;
        let output = self.gpu.buffer(4 * capacity * width, false, true)?;
        let buffers = [&self.model, &input, &output, &scratch];

        input.write(16, cast_slice(ex.group_root_mean()))?;
        if margin.is_none() {
            input.write(4 * header, cast_slice(ex.group_bias()))?;
        }
        let record = |count: usize| -> Result<Command> {
            let mut cmd = self.gpu.command()?;
            let grid = |items: usize| [(items.div_ceil(LANES) as u32).min(self.gpu.grid[0]), 1, 1];
            cmd.bind(&self.clear, &buffers)?;
            cmd.dispatch(grid(count * width))?;
            cmd.barrier();
            cmd.bind(&self.explain, &buffers)?;
            cmd.dispatch(grid(count * k))?;
            if let Some((symmetrize, diagonal)) = &self.finish {
                cmd.barrier();
                cmd.bind(symmetrize, &buffers)?;
                cmd.dispatch(grid(count * width))?;
                cmd.barrier();
                cmd.bind(diagonal, &buffers)?;
                cmd.dispatch(grid(count * k * (nf + 1)))?;
            }
            cmd.host_barrier();
            cmd.finish()?;
            Ok(cmd)
        };
        let full = record(capacity)?;
        for start in (0..rows).step_by(capacity) {
            let count = (rows - start).min(capacity);
            let end = start + count;
            let params = [
                index(count * k)?,
                index(layout.scratch)?,
                index(layout.width)?,
                u32::from(margin.is_some()),
            ];
            input.write(0, cast_slice(&params))?;
            let biases = if let Some(m) = margin {
                input.write(4 * header, cast_slice(&m[start * k..end * k]))?;
                count * k
            } else {
                k
            };
            input.write(
                4 * (header + biases),
                cast_slice(&data[start * nf..end * nf]),
            )?;
            if count == capacity {
                self.gpu.submit(&[&full])?;
            } else {
                self.gpu.submit(&[&record(count)?])?;
            }
            output.read(0, cast_slice_mut(&mut out[start * width..end * width]))?;
        }
        Ok(())
    }
}

/// Create after validating the same prefix and kind with Explainer::new.
/// No input, margin or output slice survives a synchronous compute call.
pub(crate) struct Session {
    layout: Layout,
    queues: Mutex<Vec<Queue>>,
}

impl Session {
    pub(crate) fn open(selector: &str, model: &Model, upto: usize, kind: Kind) -> Result<Self> {
        let devices = select(selector)?;
        ensure!(!devices.is_empty(), "No compute-capable Vulkan device");
        let (layout, words) = Layout::pack(model, upto, kind)?;
        let queues = devices
            .into_iter()
            .map(|info| Queue::new(info, &layout, &words))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            layout,
            queues: Mutex::new(queues),
        })
    }

    pub(crate) fn compute(
        &self,
        ex: &Explainer<'_>,
        kind: Kind,
        rows: &[f32],
        n_rows: usize,
        margin: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let layout = &self.layout;
        let k = layout.groups;
        let nf = layout.features;
        let width = product(layout.width, k)?;
        ensure!(
            kind == layout.kind
                && ex.n_trees() == layout.trees
                && ex.groups() == k
                && ex.row_width(kind)? == width
                && ex.group_bias().len() == k
                && ex.group_root_mean().len() == k,
            "Vulkan SHAP session and explainer do not match"
        );
        ensure!(
            rows.len() == product(n_rows, nf)?,
            "Invalid Vulkan SHAP input shape"
        );
        if let Some(m) = margin {
            ensure!(
                m.len() == product(n_rows, k)?,
                "Invalid Vulkan SHAP base_margin shape"
            );
        }
        let total = product(n_rows, width)?;
        let mut out = Vec::new();
        if total == 0 {
            return Ok(out);
        }
        out.try_reserve_exact(total)
            .context("Cannot allocate Vulkan SHAP result")?;
        out.resize(total, 0.0);
        let queues = self
            .queues
            .lock()
            .map_err(|_| anyhow::anyhow!("Vulkan SHAP mutex poisoned"))?;
        let devices = queues.len().min(n_rows);
        if devices == 1 {
            queues[0].run(layout, ex, rows, margin, &mut out)?;
        } else {
            std::thread::scope(|scope| -> Result<()> {
                let mut handles = Vec::with_capacity(devices);
                let mut start = 0;
                let mut remaining = out.as_mut_slice();
                for (i, queue) in queues.iter().take(devices).enumerate() {
                    let count = n_rows / devices + usize::from(i < n_rows % devices);
                    let end = start + count;
                    let data = &rows[start * nf..end * nf];
                    let biases = margin.map(|m| &m[start * k..end * k]);
                    let (dst, rest) = remaining.split_at_mut(count * width);
                    remaining = rest;
                    start = end;
                    handles.push(
                        std::thread::Builder::new().spawn_scoped(scope, move || {
                            queue.run(layout, ex, data, biases, dst)
                        })?,
                    );
                }
                let mut status = Ok(());
                for handle in handles {
                    let result = handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("Vulkan SHAP worker panicked"))
                        .and_then(|r| r);
                    status = status.and(result);
                }
                status
            })?;
        }
        Ok(out)
    }
}
