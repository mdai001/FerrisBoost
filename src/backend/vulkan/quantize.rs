//! Exact f32-to-fixed gradient quantization on a persistent Vulkan device.

use std::sync::Arc;

use anyhow::{ensure, Result};

use crate::types::{GradPair, GradPairFixed, GradQuantizer};

use super::gpu::{Buffer, Command, Gpu, Program};

const WORKGROUP_SIZE: usize = 128;
pub(super) fn amortizes_dispatch(rows: usize) -> bool {
    rows.div_ceil(WORKGROUP_SIZE) >= WORKGROUP_SIZE
}
const PARAM_BYTES: usize = 24;
const SUMMARY_WORDS: usize = 8;

/// Map a linear logical-workgroup count onto Vulkan's X/Y dispatch limits.
pub(super) fn dispatch_grid(limits: [u32; 3], groups: usize) -> Option<[u32; 3]> {
    let x_limit = limits[0] as usize;
    let y_limit = limits[1] as usize;
    if groups == 0 || x_limit == 0 || y_limit == 0 {
        return None;
    }
    let x = groups.div_ceil(groups.div_ceil(x_limit));
    let y = groups.div_ceil(x);
    (y <= y_limit).then_some([x as u32, y as u32, 1])
}

#[test]
fn dispatch_grid_balances_padding_within_xy_limits() {
    let grid = |groups| dispatch_grid([8, 3, 1], groups);
    assert_eq!(grid(8), Some([8, 1, 1]));
    assert_eq!(grid(9), Some([5, 2, 1]));
    assert_eq!(grid(17), Some([6, 3, 1])); // Prime, one padded group.
    assert_eq!(grid(24), Some([8, 3, 1]));
    assert_eq!(grid(25), None);
    assert_eq!(grid(0), None);
    assert_eq!(dispatch_grid([0, 3, 1], 1), None);
    assert_eq!(dispatch_grid([8, 0, 1], 1), None);

    let limits = [65_535, 65_535, 1];
    assert_eq!(dispatch_grid(limits, 65_537), Some([32_769, 2, 1]));
    assert_eq!(dispatch_grid(limits, 82_032), Some([41_016, 2, 1]));
}

pub(super) enum Preparation<'a> {
    Scaled(&'a GradQuantizer),
    Sample { threshold: u64, key: u64 },
}

pub(super) enum Rows {
    Sampled(GradQuantizer, usize, usize),
    Device(usize),
    Bitmap(Vec<u64>),
}

#[derive(Clone, Copy)]
pub(super) enum Input<'a> {
    Pairs(&'a [GradPair]),
    Logistic(&'a [u32]),
    Resident(usize),
}

impl<'a> Input<'a> {
    pub(super) fn len(self) -> usize {
        match self {
            Self::Pairs(pairs) => pairs.len(),
            Self::Logistic(words) => words.len(),
            Self::Resident(n) => n,
        }
    }

    pub(super) fn bytes(self) -> &'a [u8] {
        match self {
            Self::Pairs(pairs) => bytemuck::cast_slice(GradPair::flatten(pairs)),
            Self::Logistic(words) => bytemuck::cast_slice(words),
            Self::Resident(_) => &[],
        }
    }
}

/// Quantize once per tree. With a resident row arena, only a fixed-size
/// root total and count cross the fence. Other consumers retain the bitmap.
pub(crate) struct Quantizer {
    gpu: Arc<Gpu>,
    program: Option<Program>,
    roots: Option<[Program; 2]>,
    sampling: Option<[Program; 3]>,
    sample_declined: bool,
    sampled: bool,
    logistic: bool,
    pub(super) margins: Option<super::margins::Margins>,
    root_declined: bool,
    target: Option<Buffer>,
    input: Option<Buffer>,
    params: Option<Buffer>,
    output: Option<Buffer>,
    summary: Option<Buffer>,
    readback: Option<Buffer>,
    command: Option<Command>,
    buffer_rows: Option<usize>,

    host_summary: Vec<u32>,
}

impl Quantizer {
    pub(crate) fn new(gpu: Arc<Gpu>) -> Self {
        Self {
            gpu,
            program: None,
            roots: None,
            sampling: None,
            sample_declined: false,
            sampled: false,
            logistic: false,
            margins: None,
            root_declined: false,
            target: None,
            input: None,
            params: None,
            output: None,
            summary: None,
            readback: None,
            command: None,
            buffer_rows: None,

            host_summary: Vec::new(),
        }
    }

    /// The upload mapping is idle after the quantization fence until the
    /// next tree. Its first half can return one leaf value per training row.
    pub(super) fn delta_buffer(&self) -> Option<&Buffer> {
        self.input.as_ref()
    }

    pub(super) fn end_margins(&mut self, pred: Option<&mut [f32]>) -> Result<()> {
        let Some(m) = self.margins.take() else {
            return Ok(());
        };
        self.command = None;
        self.sampling = None;
        self.input = None;
        self.buffer_rows = None;
        if super::enabled("FB_VULKAN_PROFILE", false) {
            eprintln!(
                "vk_profile resident_margins samples={} updates={} init_bytes={} recovery_bytes={}",
                m.samples,
                m.updates,
                m.values.size,
                pred.as_ref().map_or(0, |p| p.len() * 4)
            );
        }
        if let Some(p) = pred {
            ensure!(
                p.len() * 8 == m.values.size,
                "invalid resident margins size"
            );
            m.values.read(0, bytemuck::cast_slice_mut(p))?;
        }
        Ok(())
    }

    pub(crate) fn prefer_device(&self, rows: usize) -> bool {
        // A host-visible heap does not eliminate repeated gradient reads.
        // On discrete GPUs amortize the summary fence over at
        // least one workgroup per lane. The planner checks the full budget.
        self.gpu.info.kind == ash::vk::PhysicalDeviceType::DISCRETE_GPU.as_raw() as u32
            && amortizes_dispatch(rows)
            && self.can_run(rows)
    }

    /// Whether this device can dispatch all rows with one workgroup per tile
    /// and hold the input, output, and compact partial summaries in buffers.
    pub(crate) fn can_run(&self, nrows: usize) -> bool {
        if !self.gpu.fp64
            || self.gpu.max_threads < WORKGROUP_SIZE
            || !self
                .gpu
                .supports_storage_bindings(super::resident::BINDINGS as u32)
        {
            return false;
        }
        let groups = nrows.div_ceil(WORKGROUP_SIZE).max(1);
        if dispatch_grid(self.gpu.grid, groups).is_none() || u32::try_from(nrows).is_err() {
            return false;
        }
        let rows = nrows.max(1);
        let Some(input_bytes) = rows.checked_mul(8) else {
            return false;
        };
        let Some(output_bytes) = rows.checked_mul(16) else {
            return false;
        };
        let Some(summary_bytes) = groups.checked_mul(SUMMARY_WORDS * 4) else {
            return false;
        };
        input_bytes <= self.gpu.max_range
            && output_bytes <= self.gpu.max_range
            && summary_bytes <= self.gpu.max_range
            && PARAM_BYTES <= self.gpu.max_range
    }

    pub(super) fn can_stage_root(&self, rows: usize) -> bool {
        !self.root_declined && amortizes_dispatch(rows) && self.can_run(rows)
    }

    pub(super) fn can_sample(&self, rows: usize) -> bool {
        self.gpu.int64 && !self.sample_declined && self.can_stage_root(rows)
    }

    /// Return the fixed pairs, exact root and either device spans or host bits.
    pub(crate) fn run(
        &mut self,
        pairs: &[GradPair],
        prep: Preparation<'_>,
        arena: Option<(Buffer, usize)>,
    ) -> Result<Option<(Buffer, GradPairFixed, Rows)>> {
        self.run_input(Input::Pairs(pairs), prep, arena)
    }

    pub(super) fn run_input(
        &mut self,
        input: Input<'_>,
        prep: Preparation<'_>,
        arena: Option<(Buffer, usize)>,
    ) -> Result<Option<(Buffer, GradPairFixed, Rows)>> {
        let resident = matches!(input, Input::Resident(_));
        ensure!(
            resident == self.margins.is_some(),
            "unexpected margin state"
        );
        if let Some(m) = self.margins.as_ref() {
            ensure!(
                m.values.size == input.len() * 8 && m.samples == m.updates,
                "stale training margins"
            );
            if m.samples == 0 {
                self.command = None;
                self.sampling = None;
                self.buffer_rows = None;
            }
        }
        let logistic = !matches!(input, Input::Pairs(_));
        ensure!(
            self.can_run(input.len()),
            "Vulkan device cannot fit the quantizer dispatch or storage buffers"
        );
        let count = u32::try_from(input.len())?;
        let sampled = matches!(prep, Preparation::Sample { .. });
        let mut params = [0u8; PARAM_BYTES];
        match prep {
            Preparation::Scaled(q) => {
                let grad_scale = q.grad_scale();
                let hess_scale = q.hess_scale();
                ensure!(
                    grad_scale.is_finite()
                        && grad_scale > 0.0
                        && hess_scale.is_finite()
                        && hess_scale > 0.0,
                    "invalid gradient quantization scale"
                );
                params[0..8].copy_from_slice(&grad_scale.to_le_bytes());
                params[8..16].copy_from_slice(&hess_scale.to_le_bytes());
            }
            Preparation::Sample { threshold, key } => {
                ensure!(
                    self.can_sample(input.len()) && arena.is_some(),
                    "invalid sampled Vulkan quantization"
                );
                params[0..8].copy_from_slice(&threshold.to_le_bytes());
                params[8..16].copy_from_slice(&key.to_le_bytes());
            }
        }

        let allocated_rows = input.len().max(1);
        let groups = input.len().div_ceil(WORKGROUP_SIZE).max(1);
        let input_bytes = allocated_rows * 8;
        let output_bytes = allocated_rows * 16;
        let summary_bytes = groups * SUMMARY_WORDS * 4;

        let target = arena.as_ref().map(|a| &a.0);
        let changed = match (&self.target, target) {
            (None, None) => false,
            (Some(old), Some(new)) => !old.same(new),
            _ => true,
        };
        ensure!(
            !logistic || sampled,
            "packed sigmoid requires sampled quantization"
        );
        if self.logistic != logistic {
            self.command = None;
            self.sampling = None;
            self.logistic = logistic;
        }
        if changed || self.sampled != sampled {
            self.sampled = sampled;
            self.command = None;
            self.target = target.cloned();
        }
        let mut rebuilt = self.buffer_rows != Some(input.len()) || self.command.is_none();
        if self.buffer_rows != Some(input.len()) {
            // These buffers are exact-sized for this row count. The input and
            // readback are host mapped; quantized pairs and partial summaries
            // remain device-only.
            self.input = Some(match &self.margins {
                Some(m) => m.values.clone(),
                None => self.gpu.buffer(input_bytes, false, true)?,
            });
            self.params = Some(self.gpu.buffer(PARAM_BYTES, false, true)?);
            self.output = Some(self.gpu.buffer(output_bytes, true, false)?);
            self.summary = Some(self.gpu.buffer(summary_bytes, true, false)?);
            self.readback = Some(self.gpu.buffer(summary_bytes, false, true)?);
            self.buffer_rows = Some(input.len());
        }

        if !sampled && self.program.is_none() {
            self.program = Some(self.gpu.program(
                include_bytes!("shaders/quantize.spv"),
                "quantize",
                4,
            )?);
            rebuilt = true;
        }

        if rebuilt {
            self.command = match self.record(groups, target) {
                Ok(command) => Some(command),
                // No work has been submitted. A driver may support the base
                // quantizer but reject the optional multi-dispatch pipeline.
                Err(error)
                    if target.is_some()
                        && error.downcast_ref::<ash::vk::Result>()
                            != Some(&ash::vk::Result::ERROR_DEVICE_LOST) =>
                {
                    self.target = None;
                    if sampled {
                        self.sampling = None;
                        self.sample_declined = true;
                    } else {
                        self.roots = None;
                        self.root_declined = true;
                    }
                    if super::enabled("FB_VULKAN_PROFILE", false) {
                        eprintln!("vk_profile root_record_failed sampled={sampled} error={error}");
                    }
                    return Ok(None);
                }
                Err(error) => return Err(error),
            };
        }

        // The sampled command decodes and masks inputs in device-local
        // storage. The same upload mapping is reused for prediction deltas.
        if !resident {
            self.input
                .as_ref()
                .expect("input buffer initialized")
                .write(0, input.bytes())?;
        }

        params[16..20].copy_from_slice(&count.to_le_bytes());
        if let Some((rows, offset)) = &arena {
            ensure!(
                *offset >= 10 && *offset + input.len() <= rows.size / 4,
                "invalid Vulkan root target"
            );
            params[20..24].copy_from_slice(&u32::try_from(*offset)?.to_le_bytes());
        }
        self.params
            .as_ref()
            .expect("parameter buffer initialized")
            .write(0, &params)?;

        self.gpu
            .submit(&[self.command.as_ref().expect("command initialized")])?;

        if target.is_some() {
            let mut words = [0u32; 10];
            let len = if sampled { 10 } else { 5 };
            self.readback
                .as_ref()
                .unwrap()
                .read(0, bytemuck::cast_slice_mut(&mut words[..len]))?;
            let root = GradPairFixed {
                grad: signed_words(words[0], words[1]),
                hess: signed_words(words[2], words[3]),
            };
            let active = words[4] as usize;
            ensure!(active <= input.len(), "invalid compact Vulkan row count");
            // Keep dense input in identity order, as in the host path.
            let kept = if active > input.len() - input.len() / 8 {
                input.len()
            } else {
                active
            };
            let rows = if sampled {
                let selected = words[9] as usize;
                ensure!(
                    selected <= input.len() && active <= selected,
                    "invalid Vulkan sampled row count"
                );
                // An out-of-range sampled margin uses a nonfinite sentinel.
                // Never publish a root for this generation. Recover the
                // margins and recompute this tree with the host objective.
                if let Some(m) = self.margins.as_mut() {
                    if words[5] >= 0x7f800000 || words[6] >= 0x7f800000 {
                        return Ok(None);
                    }
                    m.samples += 1;
                }
                let q = GradQuantizer::try_from_bounds(
                    f64::from(f32::from_bits(words[5])),
                    f64::from(f32::from_bits(words[6])),
                    input.len(),
                )?;
                // The integer exponent may disagree at a host log2 rounding
                // boundary. Never publish those fixed pairs or their root.
                if q.grad_scale().to_bits() != (u64::from(words[7]) << 52)
                    || q.hess_scale().to_bits() != (u64::from(words[8]) << 52)
                {
                    self.sample_declined = true;
                    if super::enabled("FB_VULKAN_PROFILE", false) {
                        eprintln!("vk_profile sample_scale_mismatch fallback=host");
                    }
                    return Ok(None);
                }
                Rows::Sampled(q, kept, selected)
            } else {
                Rows::Device(kept)
            };
            return Ok(Some((self.output.as_ref().unwrap().clone(), root, rows)));
        }
        self.host_summary.resize(groups * SUMMARY_WORDS, 0);
        self.readback
            .as_ref()
            .expect("readback buffer initialized")
            .read(0, bytemuck::cast_slice_mut(&mut self.host_summary))?;

        let mut root = GradPairFixed::default();
        let mut nonzero = vec![0u64; input.len().div_ceil(64)];
        for (group, words) in self.host_summary.chunks_exact(SUMMARY_WORDS).enumerate() {
            let grad = signed_words(words[0], words[1]);
            let hess = signed_words(words[2], words[3]);
            root.grad = root
                .grad
                .checked_add(grad)
                .ok_or_else(|| anyhow::anyhow!("quantized gradient root sum overflow"))?;
            root.hess = root
                .hess
                .checked_add(hess)
                .ok_or_else(|| anyhow::anyhow!("quantized Hessian root sum overflow"))?;

            let first = group * 2;
            if first < nonzero.len() {
                nonzero[first] = u64::from(words[4]) | (u64::from(words[5]) << 32);
            }
            if first + 1 < nonzero.len() {
                nonzero[first + 1] = u64::from(words[6]) | (u64::from(words[7]) << 32);
            }
        }

        Ok(Some((
            self.output
                .as_ref()
                .expect("output buffer initialized")
                .clone(),
            root,
            Rows::Bitmap(nonzero),
        )))
    }

    fn record(&mut self, groups: usize, target: Option<&Buffer>) -> Result<Command> {
        let mut command = self.gpu.command()?;
        let input = self.input.as_ref().unwrap();
        let params = self.params.as_ref().unwrap();
        let output = self.output.as_ref().unwrap();
        let summary = self.summary.as_ref().unwrap();
        let readback = self.readback.as_ref().unwrap();
        let grid = dispatch_grid(self.gpu.grid, groups)
            .ok_or_else(|| anyhow::anyhow!("quantizer workgroups exceed Vulkan X/Y limits"))?;
        if self.sampled {
            let arena = target.expect("sampled rows require arena");
            if self.sampling.is_none() {
                let shader: &[u8] = if self.margins.is_some() {
                    include_bytes!("shaders/sample_resident.spv")
                } else if self.logistic {
                    include_bytes!("shaders/sample_logistic.spv")
                } else {
                    include_bytes!("shaders/sample.spv")
                };
                let gpu = &self.gpu;
                let bindings = if self.margins.is_some() { 6 } else { 4 };
                // Compile the three independent pipelines together. Commands
                // still bind them in order with the original barriers.
                let (sample, (bounds, quantize)) = rayon::join(
                    || gpu.program(shader, "sample_pairs", bindings),
                    || {
                        rayon::join(
                            || {
                                gpu.program(
                                    include_bytes!("shaders/bounds.spv"),
                                    "sample_bounds",
                                    3,
                                )
                            },
                            || gpu.program(include_bytes!("shaders/masked.spv"), "quantize", 4),
                        )
                    },
                );
                self.sampling = Some([sample?, bounds?, quantize?]);
            }
            let [sample, bounds, quantize] = self.sampling.as_ref().unwrap();
            if let Some(m) = &self.margins {
                command.barrier();
                command.bind(
                    sample,
                    &[input, params, output, summary, &m.blocks, &m.fixes],
                )?;
            } else {
                command.bind(sample, &[input, params, output, summary])?;
            }
            command.dispatch(grid)?;
            command.barrier();
            command.bind(bounds, &[summary, params, arena])?;
            command.dispatch([1, 1, 1])?;
            command.barrier();
            command.bind(quantize, &[arena, params, output, summary])?;
        } else {
            command.bind(
                self.program.as_ref().unwrap(),
                &[input, params, output, summary],
            )?;
        }
        command.dispatch(grid)?;
        command.barrier();
        if let Some(rows) = target {
            if self.roots.is_none() {
                let code = include_bytes!("shaders/root_rows.spv");
                self.roots = Some([
                    self.gpu.program(code, "reduce_root", 3)?,
                    self.gpu.program(code, "scatter_rows", 3)?,
                ]);
            }
            let bindings = [summary, self.params.as_ref().unwrap(), rows];
            let [reduce, scatter] = self.roots.as_ref().unwrap();
            command.bind(reduce, &bindings)?;
            command.dispatch([1, 1, 1])?;
            command.barrier();
            command.bind(scatter, &bindings)?;
            command.dispatch(grid)?;
            command.barrier();
            command.copy(rows, readback, 0, 0, if self.sampled { 40 } else { 20 })?;
        } else {
            command.copy(summary, readback, 0, 0, groups * SUMMARY_WORDS * 4)?;
        }
        command.host_barrier();
        command.finish()?;
        Ok(command)
    }
}

fn signed_words(low: u32, high: u32) -> i64 {
    (u64::from(low) | (u64::from(high) << 32)) as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subsample::{row_selected, threshold_for, tree_key};

    #[test]
    #[ignore = "requires Vulkan shaderInt64, shaderFloat64 and 128 threads"]
    fn sampled_device_pairs_match_cpu() -> Result<()> {
        let mut gpu = Gpu::new(0, None)?;
        // Exercise the padded 2D dispatch on any device. 130 logical
        // workgroups map to 11 x 12, with two padded groups.
        Arc::get_mut(&mut gpu).unwrap().grid[0] = 11;
        let mut quant = Quantizer::new(gpu.clone());
        let n = 16_513;
        ensure!(quant.can_sample(n), "unsupported test device");
        let offset = n + 128;
        let arena = gpu.buffer(4 * (n + offset), true, false)?;
        let seed = 0xdce4_bffa_5a96_81e7;
        let mut input: Vec<_> = (0..n)
            .map(|i| GradPair {
                grad: (i as i32 % 79 - 39) as f32 * 0.03125,
                hess: (i % 29) as f32 * 0.125,
            })
            .collect();
        input[7] = GradPair {
            grad: 8192.0,
            hess: 64.0,
        };
        input[99] = GradPair::default();
        // Reuse one recording while changing the mask and both scales.
        for (tree, threshold) in [
            (1, 0),
            (2, threshold_for(0.6)),
            (u64::MAX, threshold_for(0.001)),
            (0x1_0000_0000, threshold_for(0.99)),
            (4, u64::MAX),
            (5, u64::MAX),
            (6, u64::MAX),
        ] {
            if tree == 5 {
                // Nonzero binary32 subnormals must survive on flushing devices.
                input.fill(GradPair::default());
                input[0].grad = f32::MIN_POSITIVE;
                input[1].grad = f32::from_bits(1);
                input[2].grad = -f32::from_bits(1);
                input[3].hess = f32::from_bits(0x007f_ffff);
            } else if tree == 6 {
                input.fill(GradPair::default());
                input[0].grad = 1.0;
                input[1].hess = 1.0;
                let q = GradQuantizer::try_new(&input, n)?;
                let half = (0.5 / q.grad_scale()) as f32;
                for (i, x) in [
                    f32::from_bits(half.to_bits() - 1),
                    half,
                    f32::from_bits(half.to_bits() + 1),
                ]
                .into_iter()
                .enumerate()
                {
                    input[i + 2] = GradPair { grad: -x, hess: x };
                }
            }
            let mut masked = input.clone();
            let mut selected = 0;
            for (i, pair) in masked.iter_mut().enumerate() {
                if row_selected(i as u64, threshold, seed, tree) {
                    selected += 1;
                } else {
                    *pair = GradPair::default();
                }
            }
            let reference = GradQuantizer::try_new(&masked, n)?;
            let expected: Vec<_> = masked.into_iter().map(|p| reference.to_fixed(p)).collect();
            let prep = Preparation::Sample {
                threshold,
                key: tree_key(seed, tree),
            };
            let (fixed, root, Rows::Sampled(q, kept, count)) = quant
                .run(&input, prep, Some((arena.clone(), offset)))?
                .expect("device sampling")
            else {
                panic!("expected a sampled root")
            };
            assert_eq!(count, selected);
            assert_eq!(q.grad_scale(), reference.grad_scale());
            assert_eq!(q.hess_scale(), reference.hess_scale());
            let mut actual = vec![0i64; 2 * n];
            fixed.read(0, bytemuck::cast_slice_mut(&mut actual))?;
            assert_eq!(actual, GradPairFixed::flatten(&expected));
            assert_eq!(root, crate::hist::node_sum(&expected, None));
            let mut ids: Vec<_> = expected
                .iter()
                .enumerate()
                .filter_map(|(i, p)| (*p != GradPairFixed::default()).then_some(i as u32))
                .collect();
            if ids.len() > n - n / 8 {
                ids = (0..n as u32).collect();
            }
            assert_eq!(kept, ids.len());
            let mut rows = vec![0u32; kept];
            arena.read(offset * 4, bytemuck::cast_slice_mut(&mut rows))?;
            assert_eq!(rows, ids);
        }
        // Reject nonfinite bounds only for rows participating in this tree.
        input[0].grad = f32::NAN;
        let mut run = |threshold| {
            quant.run(
                &input,
                Preparation::Sample { threshold, key: 0 },
                Some((arena.clone(), offset)),
            )
        };
        assert!(run(0)?.is_some());
        assert!(run(u64::MAX).is_err());
        Ok(())
    }
}
#[cfg(test)]
mod logistic_tests {
    use super::*;
    use crate::subsample::{row_selected, threshold_for, tree_key};

    #[test]
    #[ignore = "requires Vulkan shaderInt64 and a device with 128 compute threads"]
    fn sampled_logistic_pairs_match_cpu_bits() -> Result<()> {
        let gpu = Gpu::new(0, None)?;
        let n = 131_073usize;
        let groups = n.div_ceil(128);
        let program = gpu.program(
            include_bytes!("shaders/sample_logistic.spv"),
            "sample_pairs",
            4,
        )?;
        let input = gpu.buffer(n * 4, false, true)?;
        let params = gpu.buffer(24, false, true)?;
        let output = gpu.buffer(n * 16, false, true)?;
        let summaries = gpu.buffer(groups * 32, true, false)?;
        let edge_p = [
            0.0f32,
            f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            0.125,
            0.25,
            0.499_999_97,
            0.5,
            0.500_000_06,
            0.75,
            f32::from_bits(0x3f7f_fffe),
            f32::from_bits(0x3f7f_ffff),
            1.0,
        ];
        let packed: Vec<u32> = (0..n)
            .map(|row| {
                let p = if row < 2 * edge_p.len() {
                    edge_p[row % edge_p.len()]
                } else if row % 3 == 0 {
                    f32::from_bits((row as u32).wrapping_mul(0x9e3779b9) % 0x3f800001)
                } else {
                    crate::objective::sigmoid((row as i32 % 32768 - 16384) as f32 / 512.0)
                };
                let label = ((row / edge_p.len()) & 1) as u32;
                p.to_bits() | (label << 31)
            })
            .collect();
        input.write(0, bytemuck::cast_slice(&packed))?;

        let seed = 0xdce4_bffa_5a96_81e7;
        let tree = 0x1_0000_0000u64;
        let key = tree_key(seed, tree);
        let mut command = gpu.command()?;
        command.bind(&program, &[&input, &params, &output, &summaries])?;
        command.dispatch([u32::try_from(groups)?, 1, 1])?;
        command.host_barrier();
        command.finish()?;

        for threshold in [0, threshold_for(0.6), u64::MAX] {
            let words = [
                threshold as u32,
                (threshold >> 32) as u32,
                key as u32,
                (key >> 32) as u32,
                u32::try_from(n)?,
                0,
            ];
            params.write(0, bytemuck::cast_slice(&words))?;
            gpu.submit(&[&command])?;

            let mut actual = vec![0u32; 4 * n];
            output.read(0, bytemuck::cast_slice_mut(&mut actual))?;
            let mut selected = 0usize;
            for (row, &word) in packed.iter().enumerate() {
                let keep = row_selected(row as u64, threshold, seed, tree);
                selected += usize::from(keep);
                let (grad_bits, hess_bits) = if keep {
                    let p = f32::from_bits(word & 0x7fff_ffff);
                    let label = (word >> 31) as f32;
                    let pair = crate::objective::logistic_pair(p, label);
                    (pair.grad.to_bits(), pair.hess.to_bits())
                } else {
                    (0, 0)
                };
                assert_eq!(actual[4 * row], grad_bits, "gradient bits at row {row}");
                assert_eq!(actual[4 * row + 1], hess_bits, "Hessian bits at row {row}");
            }
            match threshold {
                0 => assert_eq!(selected, 0),
                u64::MAX => assert_eq!(selected, n),
                _ => assert!(selected > 0 && selected < n),
            }
        }
        Ok(())
    }
}
