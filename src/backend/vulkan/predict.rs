//! Synchronous Vulkan prediction. Each device owns one row shard and one workspace.
use super::gpu::{select, Buffer, Command, Gpu, Info, Program};
use crate::tree::Model;
use anyhow::{ensure, Context, Result};
use bytemuck::{cast_slice, cast_slice_mut};
use std::ffi::OsString;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, Mutex};

const CHUNK_BYTES: usize = 16 << 20;
const LANES: usize = 64;
const SHADER: &[u8] = include_bytes!("shaders/predict.spv");

// Compare the exact uploaded bits, including NaNs, category masks, output
// groups and leaf IDs. Base margins are supplied anew on every invocation.
#[derive(PartialEq)]
struct Key {
    selector: String,
    device_name: Option<OsString>,
    outputs: u32,
    trees: u32,
    tree_offset: u32,
    cat_offset: u32,
    words: Vec<u32>,
}

fn index(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| crate::input_err!("Vulkan prediction model exceeds u32 indexing"))
}

impl Key {
    fn pack(selector: &str, model: &Model, upto: usize, leaves: bool) -> Result<Self> {
        let trees = &model.trees[..upto.min(model.trees.len())];
        let outputs = if leaves {
            trees.len().max(1)
        } else {
            model.num_outputs()
        };
        let node_count = trees
            .iter()
            .try_fold(0usize, |n, t| n.checked_add(t.len()))
            .context("Vulkan prediction node count overflow")?;
        let root_words = trees
            .len()
            .checked_mul(2)
            .context("Vulkan tree table overflow")?;
        let fixed_words = node_count
            .checked_mul(8)
            .and_then(|n| n.checked_add(root_words))
            .context("Vulkan prediction model size overflow")?;
        index(fixed_words)?;
        let mut nodes = Vec::with_capacity(fixed_words);
        let mut roots = Vec::with_capacity(root_words);
        let mut cats = Vec::new();
        for (i, tree) in trees.iter().enumerate() {
            crate::ensure_input!(!tree.is_empty(), "empty Vulkan prediction tree");
            let root = index(nodes.len() / 8)?;
            roots.extend([root, index(i % outputs)?]);
            for (local, node) in tree.nodes.iter().enumerate() {
                let child = |id: i32| -> Result<u32> {
                    if node.is_leaf {
                        return Ok(0);
                    }
                    crate::ensure_input!(
                        id >= 0 && (id as usize) < tree.len(),
                        "invalid Vulkan prediction tree child"
                    );
                    root.checked_add(id as u32)
                        .ok_or_else(|| crate::input_err!("Vulkan tree child exceeds u32 indexing"))
                };
                let words = node.cats.as_deref().unwrap_or_default();
                let flags = u32::from(node.is_leaf)
                    | (u32::from(node.default_left) << 1)
                    | (u32::from(node.cats.is_some()) << 2);
                let value = if leaves {
                    local as f32
                } else {
                    node.leaf_value
                };
                nodes.extend([
                    node.feat,
                    node.split_cond.to_bits(),
                    child(node.left)?,
                    child(node.right)?,
                    flags,
                    value.to_bits(),
                    index(cats.len())?,
                    index(words.len())?,
                ]);
                cats.extend_from_slice(words);
            }
        }
        let tree_offset = index(nodes.len())?;
        nodes.extend(roots);
        let cat_offset = index(nodes.len())?;
        index(
            nodes
                .len()
                .checked_add(cats.len())
                .context("Vulkan category table overflow")?,
        )?;
        nodes.extend(cats);
        Ok(Self {
            selector: selector.to_owned(),
            device_name: if selector == "vulkan" {
                std::env::var_os("FB_VULKAN_TRAIN_DEVICE")
            } else {
                None
            },
            outputs: index(outputs)?,
            trees: index(trees.len())?,
            tree_offset,
            cat_offset,
            words: nodes,
        })
    }

    // Nodes have already been range-checked while packing. Check reachable
    // paths before the first submission: a cycle would never signal its fence.
    fn required_features(&self) -> Result<usize> {
        let mut state = vec![0u8; self.tree_offset as usize / 8];
        let mut stack = Vec::new();
        let mut width = 0;
        for tree in self.words[self.tree_offset as usize..self.cat_offset as usize].chunks_exact(2)
        {
            stack.push((tree[0] as usize, false));
            while let Some((id, leaving)) = stack.pop() {
                if leaving {
                    state[id] = 2;
                    continue;
                }
                if state[id] == 2 {
                    continue;
                }
                crate::ensure_input!(state[id] == 0, "Cycle in prediction tree");
                let node = &self.words[id * 8..][..8];
                if node[4] & 1 != 0 {
                    state[id] = 2;
                    continue;
                }
                width = width.max(
                    (node[0] as usize)
                        .checked_add(1)
                        .context("Invalid split feature")?,
                );
                state[id] = 1;
                stack.push((id, true));
                stack.push((node[3] as usize, false));
                stack.push((node[2] as usize, false));
            }
        }
        Ok(width)
    }
}

// Allocate a second copy only for nonlocal mappings. Allocation pressure
// leaves the original coherent storage usable. Never retry a failed submit.
fn local_copy(gpu: &Arc<Gpu>, source: &Buffer) -> Result<Option<Buffer>> {
    if source.local {
        return Ok(None);
    }
    match gpu.buffer(source.size, true, false) {
        Ok(buffer) => Ok(Some(buffer)),
        Err(err) => {
            use ash::vk::Result as Vk;
            match err.downcast_ref::<Vk>().copied() {
                Some(
                    Vk::ERROR_OUT_OF_DEVICE_MEMORY
                    | Vk::ERROR_OUT_OF_HOST_MEMORY
                    | Vk::ERROR_TOO_MANY_OBJECTS,
                )
                | None => Ok(None),
                _ => Err(err),
            }
        }
    }
}

struct Workspace {
    capacity: usize,
    buffers: Bindings,
    full: Command,
    tail: Option<(usize, Command)>,
    // The shader only reads params. Never reuse margin contents across calls.
    last_params: Option<[u32; 8]>,
}

struct Bindings {
    width: usize,
    input: Buffer,
    staged: Option<Buffer>,
    margins: Buffer,
    params: Buffer,
}

impl Bindings {
    fn record(
        &self,
        gpu: &Arc<Gpu>,
        program: &Program,
        model: &Buffer,
        count: usize,
    ) -> Result<Command> {
        let mut cmd = gpu.command()?;
        let matrix = if let Some(dst) = &self.staged {
            cmd.copy(&self.input, dst, 0, 0, 4 * count * self.width)?;
            cmd.barrier();
            dst
        } else {
            &self.input
        };
        cmd.bind(program, &[model, matrix, &self.margins, &self.params])?;
        cmd.dispatch([count.div_ceil(LANES) as u32, 1, 1])?;
        cmd.host_barrier();
        cmd.finish()?;
        Ok(cmd)
    }
}

struct Queue {
    gpu: Arc<Gpu>,
    program: Program,
    model: Buffer,
    workspace: Option<Workspace>,
    rows: usize,
}

impl Queue {
    fn new(info: Info, key: &Key) -> Result<Self> {
        let gpu = Gpu::prediction(info)?;
        ensure!(
            gpu.max_threads >= LANES,
            "Vulkan prediction requires 64 lanes"
        );
        let bytes: &[u8] = cast_slice(&key.words);
        ensure!(
            bytes.len().max(4) <= gpu.max_range,
            "Packed model exceeds maxStorageBufferRange"
        );
        let program = gpu.program(SHADER, "predict", 4)?;
        let mapped = gpu.buffer(bytes.len().max(4), false, false)?;
        mapped.write(0, if bytes.is_empty() { &[0; 4] } else { bytes })?;
        let model = if let Some(local) = local_copy(&gpu, &mapped)? {
            let mut cmd = gpu.command()?;
            cmd.copy(&mapped, &local, 0, 0, bytes.len().max(4))?;
            cmd.barrier();
            cmd.finish()?;
            gpu.submit(&[&cmd])?;
            local
        } else {
            mapped
        };
        Ok(Self {
            gpu,
            program,
            model,
            workspace: None,
            rows: 0,
        })
    }

    fn prepare(&mut self, rows: usize, width: usize, outputs: usize) -> Result<()> {
        let stride = width
            .max(outputs)
            .checked_mul(4)
            .context("Prediction row too wide")?;
        let capacity = rows
            .min((self.gpu.grid[0] as usize).saturating_mul(LANES))
            .min(self.gpu.max_range.min(CHUNK_BYTES.max(stride)) / stride)
            .min(u32::MAX as usize / width.max(outputs));
        ensure!(
            capacity > 0,
            "One prediction row exceeds the chunk buffer limit"
        );
        if self
            .workspace
            .as_ref()
            .is_some_and(|w| w.buffers.width == width && w.capacity >= capacity)
        {
            return Ok(());
        }
        // The previous fence has completed. Release its recorded commands
        // and all retained buffer handles before growing the workspace.
        self.workspace = None;
        let gpu = &self.gpu;
        let input = gpu.buffer((4 * capacity * width).max(4), false, false)?;
        let margins = gpu.buffer(4 * capacity * outputs, false, true)?;
        let params = gpu.buffer(32, false, false)?;
        let staged = if width == 0 {
            None
        } else {
            local_copy(gpu, &input)?
        };
        let buffers = Bindings {
            width,
            input,
            staged,
            margins,
            params,
        };
        let full = buffers.record(gpu, &self.program, &self.model, capacity)?;
        self.workspace = Some(Workspace {
            capacity,
            buffers,
            full,
            tail: None,
            last_params: None,
        });
        Ok(())
    }

    fn run(
        &mut self,
        key: &Key,
        data: &[f32],
        width: usize,
        result: &mut [f32],
        scalar_base: Option<f32>,
    ) -> Result<()> {
        let outputs = key.outputs as usize;
        let rows = result.len() / outputs;
        self.prepare(rows, width, outputs)?;
        let ws = self
            .workspace
            .as_mut()
            .context("Missing prediction workspace")?;
        let b = &ws.buffers;
        for start in (0..rows).step_by(ws.capacity) {
            let count = ws.capacity.min(rows - start);
            let end = start + count;
            let out = &mut result[start * outputs..end * outputs];
            if width != 0 {
                b.input
                    .write(0, cast_slice(&data[start * width..end * width]))?;
            }
            if scalar_base.is_none() {
                b.margins.write(0, cast_slice(out))?;
            }
            let params = [
                count as u32,
                width as u32,
                key.outputs,
                key.trees,
                key.tree_offset,
                key.cat_offset,
                scalar_base.map_or(0, f32::to_bits),
                u32::from(scalar_base.is_some()),
            ];
            if ws.last_params != Some(params) {
                b.params.write(0, cast_slice(&params))?;
                ws.last_params = Some(params);
            }

            // A mapped dispatch masks excess lanes using params.rows. A copy
            // must itself stop at the live row count, even on a smaller call.
            let cmd = if b.staged.is_some() && count < ws.capacity {
                if ws.tail.as_ref().map(|(n, _)| *n) != Some(count) {
                    let cmd = b.record(&self.gpu, &self.program, &self.model, count)?;
                    ws.tail = Some((count, cmd));
                }
                &ws.tail.as_ref().context("Missing prediction tail")?.1
            } else {
                &ws.full
            };
            self.gpu.submit(&[cmd])?;
            b.margins.read(0, cast_slice_mut(out))?;
        }
        self.rows += rows;
        Ok(())
    }
}

struct Backend {
    key: Key,
    required: usize,
    queues: Vec<Queue>,
}

impl Backend {
    fn new(key: Key) -> Result<Self> {
        let required = key.required_features()?;
        let devices = select(&key.selector)?;
        ensure!(!devices.is_empty(), "No compute-capable Vulkan device");
        let queues = devices
            .into_iter()
            .map(|info| Queue::new(info, &key))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            key,
            required,
            queues,
        })
    }

    fn run(
        &mut self,
        data: &[f32],
        rows: usize,
        width: usize,
        result: &mut [f32],
        scalar_base: Option<f32>,
    ) -> Result<()> {
        crate::ensure_input!(
            width >= self.required
                && width <= u32::MAX as usize
                && rows.checked_mul(width) == Some(data.len())
                && rows.checked_mul(self.key.outputs as usize) == Some(result.len()),
            "Inconsistent prediction matrix or initial margin dimensions"
        );
        if rows == 0 {
            return Ok(());
        }
        let key = &self.key;
        let devices = self.queues.len();
        if devices == 1 || rows == 1 {
            return self.queues[0].run(key, data, width, result, scalar_base);
        }
        // No global worker pool to inherit after fork. The scope also waits
        // for every outstanding queue when spawning or scoring a shard fails.
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(devices);
            let mut rest = result;
            let mut start = 0;
            for (i, queue) in self.queues.iter_mut().take(rows).enumerate() {
                let n = rows / devices + usize::from(i < rows % devices);
                let x = &data[start * width..(start + n) * width];
                let (out, next) = rest.split_at_mut(n * key.outputs as usize);
                rest = next;
                start += n;
                handles.push(
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || queue.run(key, x, width, out, scalar_base))?,
                );
            }
            let mut result = Ok(());
            for handle in handles {
                let shard = handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("Vulkan prediction worker panicked"))
                    .and_then(|r| r);
                result = result.and(shard);
            }
            result
        })
    }
}

#[derive(Default)]
struct Idle {
    generation: u64,
    backend: Option<Backend>,
}

struct ProcessCache {
    pid: u32,
    idle: Mutex<Idle>,
}

// A fork may inherit a locked mutex. Never lock it or run destructors on
// the parent's Vulkan handles. Publish one permanent slot per process.
fn cache() -> &'static Mutex<Idle> {
    static CURRENT: AtomicPtr<ProcessCache> = AtomicPtr::new(std::ptr::null_mut());
    let pid = std::process::id();
    loop {
        let ptr = CURRENT.load(Ordering::Acquire);
        // SAFETY: published slots live for the process lifetime. Only their
        // immutable pid is accessed before deciding whether the lock is ours.
        if let Some(current) = unsafe { ptr.as_ref() } {
            if current.pid == pid {
                return &current.idle;
            }
        }
        let fresh = Box::into_raw(Box::new(ProcessCache {
            pid,
            idle: Mutex::default(),
        }));
        if CURRENT
            .compare_exchange(ptr, fresh, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            // SAFETY: the failed exchange did not publish this allocation.
            unsafe { drop(Box::from_raw(fresh)) };
        }
    }
}

/// Release idle prediction storage before training. Outstanding leases from
/// the previous generation must release their own devices on return.
pub(crate) fn drain() {
    let mut idle = cache().lock().unwrap_or_else(|e| e.into_inner());
    idle.generation = idle.generation.wrapping_add(1);
    let old = idle.backend.take();
    drop(idle);
    drop(old);
}

pub(crate) struct Session {
    pid: u32,
    generation: u64,
    backend: Option<Mutex<Option<Backend>>>,
    base: Vec<f32>,
    leaf_trees: Option<usize>,
}

impl Session {
    pub(crate) fn open(selector: &str, model: &Model, upto: usize, leaves: bool) -> Result<Self> {
        let key = Key::pack(selector, model, upto, leaves)?;
        let leaf_trees = leaves.then_some(key.trees as usize);
        let base = if leaves {
            vec![0.0; key.outputs as usize]
        } else if key.outputs == 1 {
            vec![crate::train::base_margin(model.objective, model.base_score)]
        } else {
            model.class_base_margins.clone()
        };
        let (generation, previous) = {
            let mut idle = cache().lock().unwrap_or_else(|e| e.into_inner());
            (idle.generation, idle.backend.take())
        };
        let backend = match previous {
            Some(mut backend) if backend.key == key => {
                for queue in &mut backend.queues {
                    queue.rows = 0;
                }
                backend
            }
            other => {
                drop(other);
                Backend::new(key)?
            }
        };
        Ok(Self {
            pid: std::process::id(),
            generation,
            backend: Some(Mutex::new(Some(backend))),
            base,
            leaf_trees,
        })
    }

    pub(crate) fn predict(
        &self,
        data: &[f32],
        rows: usize,
        width: usize,
        init: Option<&[f32]>,
        leaf_trees: Option<usize>,
    ) -> Result<Vec<f32>> {
        ensure!(
            self.pid == std::process::id(),
            "Prediction session cannot be used after fork"
        );
        ensure!(
            leaf_trees == self.leaf_trees,
            "Unexpected Vulkan prediction output mode"
        );
        if leaf_trees == Some(0) {
            return Ok(Vec::new());
        }
        let outputs = self.base.len();
        let len = rows
            .checked_mul(outputs)
            .context("Prediction output size overflow")?;
        crate::ensure_input!(
            len <= isize::MAX as usize / 4,
            "Prediction output too large"
        );
        // A scalar model intercept is uniform across all rows and shards.
        // Pass its bits with the dispatch, including on a reused model.
        let scalar_base =
            (outputs == 1 && init.is_none() && leaf_trees.is_none()).then(|| self.base[0]);
        let mut result = match init {
            Some(values) => {
                crate::ensure_input!(
                    values.len() == len,
                    "base_margin has {} values, the data has {rows} rows x {outputs} outputs",
                    values.len()
                );
                values.to_vec()
            }
            None if scalar_base.is_some() => vec![0.0; rows],
            None => self.base.repeat(rows),
        };
        let mut slot = self
            .backend
            .as_ref()
            .context("Closed prediction session")?
            .lock()
            .map_err(|_| anyhow::anyhow!("Poisoned Vulkan prediction session"))?;
        // Return the backend only after successful completion of all shards.
        let mut backend = slot.take().context("Invalidated prediction session")?;
        backend.run(data, rows, width, &mut result, scalar_base)?;
        *slot = Some(backend);
        Ok(result)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let Some(slot) = self.backend.take() else {
            return;
        };
        if self.pid != std::process::id() {
            std::mem::forget(slot);
            return;
        }
        let Ok(Some(backend)) = slot.into_inner() else {
            return;
        };
        if std::env::var_os("FB_VULKAN_TRAIN_STATS").is_some_and(|v| !v.is_empty()) {
            use std::io::Write;
            for queue in &backend.queues {
                let _ = writeln!(
                    std::io::stderr(),
                    "VULKAN_PREDICT index={} rows={}",
                    queue.gpu.info.index,
                    queue.rows
                );
            }
        }
        let mut idle = cache().lock().unwrap_or_else(|e| e.into_inner());
        if !std::thread::panicking() && idle.generation == self.generation && idle.backend.is_none()
        {
            idle.backend = Some(backend);
        }
    }
}
