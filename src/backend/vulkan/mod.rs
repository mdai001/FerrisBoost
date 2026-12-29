//! Native Vulkan training backend. The Python extension selects a device once.
//! All callbacks from the tree builder operate on borrowed Rust slices.
use std::sync::{Arc, Mutex, MutexGuard};

use anyhow::{ensure, Context, Result};
use rayon::prelude::*;

use crate::{
    bins::BinSlice,
    hist::HistogramBackend,
    split::SplitCandidate,
    types::{GradPair, GradPairFixed, GradQuantizer, RowId},
};
use gpu::{optional_allocation, Buffer, Gpu};
use resident::{Engine, Level};

mod basic;
pub(crate) mod explain;
pub(crate) mod gpu;
mod margins;
pub(crate) mod predict;
mod quantize;
mod resident;
use resident::stream;
mod leaf;

// The traversal kernel can read two physical blocks. Coalesce narrow
// columns when that removes a host traversal. Leave space for shared pairs,
// the arena and staging, and keep wide matrices split for streaming.
pub(crate) fn narrow_block_width(
    rows: u64,
    features: usize,
    bins: usize,
    depth: u32,
    fallback: usize,
    range: usize,
    budget: usize,
) -> usize {
    let rows = usize::try_from(rows).unwrap_or(usize::MAX).max(1);
    let peak = 1usize << (depth - 1);
    let hist = bins.max(1) * peak * 16;
    let limit = (range / rows).min(range / hist).min(65535);
    let cap = if budget == 0 {
        limit
    } else {
        limit.min((budget / 4) / rows.saturating_add(hist))
    }
    .max(1);
    if budget > 0 && rows <= range / 16 && features <= cap * 2 {
        features.max(1).div_ceil(features.max(1).div_ceil(cap))
    } else {
        fallback.min(cap).max(1)
    }
}

#[test]
fn narrow_block_width_obeys_each_storage_range() {
    // Eight bins at depth two need 256 histogram bytes per feature.
    let width = |range| narrow_block_width(64, 8, 8, 2, 3, range, 1 << 20);
    assert_eq!(width(2_048), 8);
    assert_eq!(width(2_047), 4);

    // The shared fixed pairs need exactly 168,000,000 bytes.
    let full = |range| narrow_block_width(10_500_000, 28, 255, 6, 4, range, 2 << 30);
    assert_eq!(full(512 << 20), 28);
    assert_eq!(full(168_000_000), 14);
    assert_eq!(full(167_999_999), 4);

    // Here the column payload limits even the streaming fallback.
    assert_eq!(narrow_block_width(128, 64, 2, 2, 32, 2_048, 1 << 20), 16);
    assert_eq!(narrow_block_width(128, 64, 2, 2, 32, 2_047, 1 << 20), 15);
}

#[test]
fn narrow_block_width_balances_only_one_or_two_budgeted_blocks() {
    // One quarter of 4,096 bytes holds eight columns of 64 + 64 bytes.
    let width = |features, budget| narrow_block_width(64, features, 2, 2, 3, 4_096, budget);
    assert_eq!(width(8, 4_096), 8);
    assert_eq!(width(8, 4_095), 4);
    assert_eq!(width(9, 4_096), 5);
    assert_eq!(width(16, 4_096), 8);
    assert_eq!(width(17, 4_096), 3);
    assert_eq!(width(8, 0), 3);
    assert_eq!(width(8, 1), 1);
}

// A physical width is measured in bytes per row. The same width can
// hold twice as many byte columns as wide columns. Size both shapes
// before the source is binned, then let resident admission check the
// actual cuts, scratch space and sampled features.
pub(crate) fn wide_block_width(
    rows: u64,
    features: usize,
    bins: usize,
    depth: u32,
    fallback: usize,
    range: usize,
    budget: usize,
) -> usize {
    if !(2..=8).contains(&depth) || rows == 0 || features == 0 || budget == 0 {
        return fallback;
    }
    let rows = rows as u128;
    let range = range as u128;
    let peak = 1u128 << (depth - 1);
    // One shared pair per row. Every physical column retains its bins
    // and two histogram generations, with half as many parent slots.
    let column = 2 * rows;
    let hist = bins.max(2 * 255) as u128 * peak * 16;
    let pairs = rows * 16;
    let per_feature = column + hist + hist / 2;
    if pairs > range || (features as u128) > (budget as u128).saturating_sub(pairs) / per_feature {
        return fallback;
    }
    // Keep at most one wide feature per score group at full sampling.
    // Balance the tail across blocks instead of allocating a tiny last block.
    let limit = (range / column.max(hist)).min(512) as usize;
    if limit == 0 {
        return fallback;
    }
    let width = features.div_ceil(features.div_ceil(limit));
    fallback.max(2 * width)
}

#[test]
fn wide_width_respects_range_budget_and_depth() {
    // 1,024 rows, 512 bins and depth 2 need 2 KiB columns,
    // 16 KiB histograms, 8 KiB parents and one shared 16 KiB buffer.
    let choose = |range, budget, depth| wide_block_width(1024, 12, 512, depth, 2, range, budget);
    let total = (16 + 12 * 26) << 10;
    // The column limit, independently of the histogram. A two-block
    // solution would exceed the per-buffer range even with ample VRAM.
    assert_eq!(
        wide_block_width(380_000, 2000, 1000, 6, 258, 512 << 20, 4_000_000_000),
        1000
    );
    assert_eq!(
        wide_block_width(380_000, 2000, 1000, 6, 258, 256 << 20, 4_000_000_000),
        668
    );
    assert_eq!(
        wide_block_width(380_000, 2000, 1000, 6, 258, 512 << 20, 2_000_000_000),
        258
    );
    assert_eq!(choose(6 * 16384, total, 2), 12);
    assert_eq!(choose(6 * 16384 - 1, total, 2), 8);
    assert_eq!(choose(6 * 16384, total - 1, 2), 2);
    assert_eq!(choose(6 * 16384, total, 3), 2);
    assert_eq!(choose(6 * 16384, usize::MAX, 9), 2);
    assert_eq!(choose(0, usize::MAX, 2), 2);
    assert_eq!(
        wide_block_width(8192, 1025, 256, 2, 4, 128 << 20, 1 << 30),
        684
    );
    assert_eq!(
        wide_block_width(u64::MAX, 2000, 1000, 6, 128, usize::MAX, usize::MAX),
        128
    );
}

type Winner = Option<SplitCandidate>;
type Packets = Vec<[u8; 64]>;

struct Worker {
    gpu: Arc<Gpu>,
    basic: Option<basic::Basic>,
    engine: Option<Engine>,
    stream: Option<stream::Stream>,
    streaming: bool,
    quant: quantize::Quantizer,
    margin_table: margins::Table,
    pending: Option<(Buffer, Option<usize>)>,
    updates: Option<leaf::Updates>,
    sampled_cache_declined: bool,
    rows: usize,
    depth: usize,
    leaves: usize,
    budget: Option<usize>,
}
impl Worker {
    fn basic(&mut self) -> Result<&mut basic::Basic> {
        if self.basic.is_none() {
            self.basic = Some(basic::Basic::new(self.gpu.clone())?);
        }
        self.basic.as_mut().context("missing Vulkan pipeline")
    }
    fn root_target(&mut self, rows: usize) -> Result<(Buffer, usize)> {
        self.stream = None;
        if self.engine.is_none() {
            self.engine = Some(Engine::new(self.gpu.clone(), self.depth, self.leaves)?);
        }
        self.resident()?.root_target(rows)
    }
    fn resident(&mut self) -> Result<&mut Engine> {
        self.engine.as_mut().context("no resident Vulkan tree")
    }
    fn begin(
        &mut self,
        pairs: &[GradPairFixed],
        blocks: &[(usize, &[u32])],
        columns: Option<usize>,
    ) -> Result<bool> {
        if self.pending.is_none() {
            self.rows = pairs.len();
        }
        self.streaming = false;
        let pending = self.pending.take();
        if !self.gpu.fp64
            || self.depth == 0
            || self.depth > crate::types::MAX_DEPTH_LIMIT as usize
            || self.rows == 0
        {
            return Ok(false);
        }
        if !blocks.is_empty() {
            if self.engine.take().is_some() && pending.is_none() {
                // Cached descriptors retain the old arena. Retire them and
                // the fixed pairs before allocating the streaming frontier.
                self.quant = quantize::Quantizer::new(self.gpu.clone());
            }
            if let Some(budget) = self.budget {
                let st = self.stream.get_or_insert_with(|| {
                    // The stream estimate already includes the fixed pairs. At
                    // first use, charge all *other* live allocations (including
                    // the quantizer input, summary and readback) at driver size.
                    // Later calls reuse this frontier, so never subtract it twice.
                    let fixed = if pending.is_some() { self.rows * 16 } else { 0 };
                    let available = self.gpu.spare_bytes().saturating_add(fixed);
                    stream::Stream::new(self.gpu.clone(), self.depth, budget.min(available))
                });
                self.streaming = st.begin(
                    pairs,
                    blocks,
                    columns,
                    pending.as_ref().map(|(buffer, _)| (buffer, self.rows)),
                )?;
                if !self.streaming {
                    self.stream = None;
                }
            }
            if !self.streaming {
                // Basic consumes the same device pairs if the tiled frontier did not fit.
                self.pending = pending;
            }
            return Ok(self.streaming);
        }
        self.stream = None;
        if self.depth > 8 && pending.is_none() {
            return Ok(false);
        }
        if self.engine.is_none() {
            self.engine = Some(Engine::new(self.gpu.clone(), self.depth, self.leaves)?);
        }
        if let Some((buffer, active)) = pending {
            let n = self.rows;
            self.resident()?.begin_buffer(&buffer, n, active)?;
        } else {
            self.resident()?.begin(pairs)?;
        }
        Ok(false)
    }
}

// Match COLUMNS in reuse.wgsl. Avoid repeating the index and gradient
// loads for columns already covered by one wide histogram workgroup.
const REUSE_COLUMNS: usize = 16;
pub(crate) struct VulkanHist {
    workers: Vec<Mutex<Worker>>,
    resident_capable: bool,
    batch_roots: bool,
    device_quant: Option<bool>,
    leaf_updates: bool,
}
fn enabled(name: &str, default: bool) -> bool {
    std::env::var(name).map_or(default, |s| s == "1")
}
impl VulkanHist {
    // Split a streamed block at feature boundaries. The slices handed to
    // different devices are disjoint even for uneven and empty bin ranges.
    fn build_shards(
        &self,
        bytes: &[u8],
        width: usize,
        stride: usize,
        offsets: &[u32],
        targets: &mut [(&[RowId], &mut [GradPairFixed])],
    ) -> Result<()> {
        let features = offsets.len() - 1;
        let count = features.min(self.workers.len());
        ensure!(
            bytes.len() / stride == features
                && offsets[0] == 0
                && offsets.windows(2).all(|pair| pair[0] <= pair[1]),
            "invalid sharded Vulkan columns"
        );
        let mut shards: Vec<_> = (0..count)
            .map(|_| Vec::with_capacity(targets.len()))
            .collect();
        for (rows, output) in targets.iter_mut() {
            ensure!(
                output.len() == offsets[features] as usize,
                "invalid Vulkan histogram size"
            );
            let mut rest = &mut output[..];
            for (i, shard) in shards.iter_mut().enumerate() {
                let lo = i * features / count;
                let hi = (i + 1) * features / count;
                let (part, tail) = rest.split_at_mut((offsets[hi] - offsets[lo]) as usize);
                shard.push((*rows, part));
                rest = tail;
            }
        }
        shards
            .into_par_iter()
            .enumerate()
            .try_for_each(|(i, mut shard)| {
                let lo = i * features / count;
                let hi = (i + 1) * features / count;
                let local: Vec<_> = offsets[lo..=hi].iter().map(|o| o - offsets[lo]).collect();
                let mut w = self.worker(i)?;
                let fixed = w
                    .pending
                    .as_ref()
                    .context("missing sharded Vulkan gradients")?
                    .0
                    .clone();
                let rows = w.rows;
                w.basic()?.build(
                    &bytes[lo * stride..hi * stride],
                    width,
                    &local,
                    &[],
                    &mut shard,
                    Some((&fixed, rows)),
                )
            })
    }

    fn sample_input(
        &self,
        input: quantize::Input<'_>,
        threshold: u64,
        tree_key: u64,
    ) -> Result<Option<(GradQuantizer, GradPairFixed, usize, usize)>> {
        // Multiple column owners still partition from a common host row order.
        // They need the bitmap path, including when the first GPU can sample.
        if self.workers.len() != 1 {
            return Ok(None);
        }
        let mut w = self.worker(0)?;
        if !w.quant.can_sample(input.len()) {
            return Ok(None);
        }
        let first = w.rows == 0;
        let arena = w.root_target(input.len())?;
        let prep = quantize::Preparation::Sample {
            threshold,
            key: tree_key,
        };
        let Some((buffer, root, rows)) = w.quant.run_input(input, prep, Some(arena))? else {
            return Ok(None);
        };
        let quantize::Rows::Sampled(q, active, selected) = rows else {
            anyhow::bail!("missing Vulkan sampled root")
        };
        w.pending = Some((buffer, Some(active)));
        w.rows = input.len();
        if first && enabled("FB_VULKAN_PROFILE", false) {
            eprintln!(
                "vk_profile device_quant rows={} device_root=true readback_bytes=40 sampled=true selected={selected} logistic={} upload_bytes={}",
                input.len(),
                !matches!(input, quantize::Input::Pairs(_)),
                input.bytes().len()
            );
        }
        Ok(Some((q, root, active, selected)))
    }
    pub(crate) fn new(
        selector: &str,
        depth: u32,
        params: &crate::types::TrainParams,
        rows: usize,
        features: usize,
    ) -> Result<(Self, Option<usize>)> {
        Self::new_with_device(selector, depth, params, rows, features, Gpu::training)
    }

    pub(crate) fn new_with_device(
        selector: &str,
        depth: u32,
        params: &crate::types::TrainParams,
        rows: usize,
        features: usize,
        open: impl Fn(gpu::Info, Option<usize>, usize, bool) -> Result<Arc<Gpu>>,
    ) -> Result<(Self, Option<usize>)> {
        ensure!(
            params.gpu_math == crate::types::GpuMath::Exact,
            "Vulkan supports only gpu_math='exact'. Use CUDA for gpu_math='fast'"
        );
        let explicit = params.device_quantize == Some(true);
        let leaves = params.max_leaves;
        let budget = params.gpu_memory_budget;
        ensure!(budget != Some(0), "gpu_memory_budget must be positive");
        let selected = gpu::select(selector)?;
        ensure!(!selected.is_empty(), "No Vulkan devices selected");
        if explicit {
            ensure!(
                depth <= crate::types::MAX_DEPTH_LIMIT,
                "Vulkan device_quantize=True requires max_depth 0..=14"
            );
        }
        let mut leaf_updates = enabled("FB_VULKAN_LEAF", false) && selected.len() == 1;
        let budget = budget.or_else(|| selected.iter().map(|x| x.budget).min().filter(|&b| b > 0));
        let mut workers = Vec::new();
        // Decide what to request before opening the logical device. The
        // resident scheduler further restricts this using actual block shapes.
        let selected_columns =
            ((features as f64) * f64::from(params.colsample_bytree)).ceil() as usize;
        let units = selected_columns
            .div_ceil(REUSE_COLUMNS)
            .max(features.div_ceil(params.cols_per_block.max(1)));
        let capacity = if selected.len() == 1
            && (1..=8).contains(&depth)
            && quantize::amortizes_dispatch(rows)
            && params.max_bin > 255
        {
            units.clamp(2, 8)
        } else {
            1
        };
        let mut resident_capable = true;
        let single = selected.len() == 1;
        for info in selected {
            // Opening a queue does not imply a usable parallel block. The
            // scheduler checks the actual plan after column selection.
            let auto_blocks = capacity > 1
                && params.max_bin <= 1024
                && selected_columns >= 2 * REUSE_COLUMNS
                && (features > params.cols_per_block.max(1)
                    || features.saturating_mul(rows).saturating_mul(2) > info.max_range);
            let gpu = if single {
                open(info, budget, capacity, auto_blocks)?
            } else {
                Gpu::training(info, budget, capacity, auto_blocks)?
            };
            if explicit {
                quantize::check_device(&gpu, rows).with_context(|| {
                    format!("Vulkan device_quantize=True on vulkan:{}", gpu.info.index)
                })?;
            }
            ensure!(
                gpu.supports_storage_bindings(5),
                "Vulkan training requires five storage buffer bindings"
            );
            resident_capable &= gpu.fp64
                && gpu.max_threads >= 128
                && gpu.supports_storage_bindings(resident::BINDINGS as u32);
            leaf_updates &= gpu.max_threads >= 256;
            workers.push(Mutex::new(Worker {
                quant: quantize::Quantizer::new(gpu.clone()),
                margin_table: margins::Table::default(),
                pending: None,
                updates: None,
                sampled_cache_declined: false,
                rows: 0,
                gpu,
                basic: None,
                engine: None,
                stream: None,
                streaming: false,
                depth: depth as usize,
                leaves: leaves as usize,
                budget,
            }));
        }
        Ok((
            Self {
                workers,
                resident_capable,
                batch_roots: resident_capable && single && enabled("FB_VULKAN_BATCH_ROOTS", true),
                device_quant: params
                    .device_quantize
                    .or_else(|| std::env::var("FB_VULKAN_QUANTIZE").ok().map(|v| v == "1")),
                leaf_updates: leaf_updates && resident_capable,
            },
            budget,
        ))
    }
    // Only the Python single-file reader currently offers an idle caller.
    #[cfg(feature = "python")]
    pub(crate) fn prepare_logistic(
        &mut self,
        rows: usize,
        features: usize,
        rounds: usize,
        waiting: &dyn Fn() -> bool,
    ) {
        if rounds < 2
            || self.leaf_updates
            || !self.defer_quantization(rows)
            || !self.supports_packed_logistic(rows)
            || !self.resident_margins(true, rows.saturating_mul(rounds))
            || !enabled("FB_VULKAN_OVERLAP_TABLE", true)
        {
            return;
        }
        let started = std::time::Instant::now();
        if let Ok(w) = self.workers[0].get_mut() {
            // A lower bound only. Fixed pairs, row indices, resident margins,
            // upload scratch, one row map and the narrow column payload.
            // Full admission uses the actual bin counts after ingestion.
            let minimum = (16 + 8 + 8 + 8 + 4usize)
                .saturating_add(features)
                .saturating_mul(rows);
            if w.budget.is_some_and(|limit| minimum <= limit) && waiting() {
                w.margin_table = margins::Table::while_reading(waiting);
            }
        }
        if enabled("FB_VULKAN_PROFILE", false) {
            eprintln!(
                "vk_profile exact_table overlap_ms={:.3}",
                started.elapsed().as_secs_f64() * 1e3
            );
        }
    }
    fn worker(&self, i: usize) -> Result<MutexGuard<'_, Worker>> {
        self.workers[i]
            .lock()
            .map_err(|_| anyhow::anyhow!("Vulkan training session poisoned"))
    }
}
impl Drop for VulkanHist {
    fn drop(&mut self) {
        if enabled("FB_VULKAN_PROFILE", false) {
            for worker in &self.workers {
                if let Ok(w) = worker.lock() {
                    eprintln!("vk_profile peak_bytes={}", w.gpu.peak());
                }
            }
        }
    }
}
fn decode(packets: Packets, offsets: &[u32]) -> Result<Vec<Winner>> {
    packets.iter().map(|p| decode_score(p, offsets)).collect()
}
impl HistogramBackend for VulkanHist {
    fn is_vulkan(&self) -> bool {
        true
    }

    fn build(
        &self,
        data: BinSlice<'_>,
        selected: Option<&[usize]>,
        offsets: &[u32],
        pairs: &[GradPairFixed],
        targets: &mut [(&[RowId], &mut [GradPairFixed])],
    ) -> Result<()> {
        let width = data.width().bytes();
        let mut worker = self.worker(0)?;
        let device = if pairs.is_empty() {
            Some((
                worker
                    .pending
                    .as_ref()
                    .context("missing blocked Vulkan gradients")?
                    .0
                    .clone(),
                worker.rows,
            ))
        } else {
            None
        };
        let stride = device
            .as_ref()
            .map_or(pairs.len(), |(_, rows)| *rows)
            .checked_mul(width)
            .context("Vulkan column size overflow")?;
        let bytes = data.as_le_bytes();
        ensure!(
            stride > 0 && bytes.len() % stride == 0,
            "invalid Vulkan column shape"
        );
        let cols = bytes.len() / stride;
        ensure!(
            selected.map_or(cols, <[usize]>::len) + 1 == offsets.len(),
            "invalid Vulkan offsets"
        );
        if targets.is_empty() || offsets.len() == 1 {
            return Ok(());
        }
        let packed;
        let bytes = if let Some(slots) = selected {
            let mut body = Vec::with_capacity(
                slots
                    .len()
                    .checked_mul(stride)
                    .context("packed column size")?,
            );
            for &slot in slots {
                ensure!(slot < cols, "feature outside Vulkan block");
                body.extend_from_slice(&bytes[slot * stride..(slot + 1) * stride]);
            }
            packed = body;
            &packed[..]
        } else {
            bytes
        };
        if self.workers.len() > 1 && device.is_some() && offsets.len() > 2 {
            drop(worker);
            return self.build_shards(bytes, width, stride, offsets, targets);
        }
        worker.basic()?.build(
            bytes,
            width,
            offsets,
            pairs,
            targets,
            device.as_ref().map(|(buffer, rows)| (buffer, *rows)),
        )
    }
    fn begin_rules(
        &self,
        pairs: &[GradPairFixed],
        bytes: usize,
        width: usize,
        bins: usize,
        physical_blocks: usize,
    ) -> Result<bool> {
        if !self.resident_capable || self.workers.len() != 1 {
            return Ok(false);
        }
        let mut w = self.worker(0)?;
        if !resident::rule_allocations_fit(physical_blocks, w.gpu.allocation_limit())
            || w.gpu.shared_bytes < 4096
            || bytes > w.gpu.max_range
            || bins.div_ceil(64) > w.gpu.grid[0] as usize
        {
            return Ok(false);
        }
        // Keep pending fixed pairs alive for Basic if the optional rule
        // frontier cannot be reserved. No columns have been consumed yet.
        let prepared = (|| -> Result<bool> {
            if w.engine.is_none() {
                w.engine = Some(Engine::new(w.gpu.clone(), w.depth, w.leaves)?);
            }
            let device = if pairs.is_empty() {
                Some(
                    w.pending
                        .as_ref()
                        .context("missing Vulkan rule gradients")?
                        .0
                        .clone(),
                )
            } else {
                w.rows = pairs.len();
                None
            };
            let rows = w.rows;
            let engine = w.resident()?;
            engine.prepare_rules(bytes, width)?;
            if let Some(buffer) = device {
                engine.begin_buffer(&buffer, rows, None)?;
            } else {
                engine.begin(pairs)?;
            }
            Ok(true)
        })();
        match prepared {
            Err(e)
                if e.downcast_ref::<ash::vk::Result>()
                    != Some(&ash::vk::Result::ERROR_DEVICE_LOST) =>
            {
                w.engine = None;
                if enabled("FB_VULKAN_PROFILE", false) {
                    eprintln!("vk_profile rules_declined {e}");
                }
                Ok(false)
            }
            result => result,
        }
    }
    fn rule_level(
        &self,
        id: usize,
        depth: usize,
        cache_shape: Option<(usize, usize)>,
        data: Option<BinSlice<'_>>,
        selected: Option<&[usize]>,
        offsets: &[u32],
        rows: &[RowId],
        nodes: &[[u32; 4]],
        totals: &[GradPairFixed],
        inv_scales: [f64; 2],
        rules: crate::hist::SplitRules<'_>,
    ) -> Result<Vec<Winner>> {
        let p = rules.params;
        let level = Level {
            id,
            depth,
            cache_shape,
            width: data.map_or(0, |d| d.width().bytes()),
            data: data.map(|d| d.as_le_bytes()),
            selected,
            offsets,
            rows,
            nodes,
            totals,
            inv_scales,
            params: [p.lambda, p.gamma, p.min_child_weight],
        };
        let packets = self
            .worker(0)?
            .resident()?
            .run_inner(level, false, Some(&rules))?;
        resident::special::decode(packets, totals, &rules, offsets)
    }
    fn begin_tree(
        &self,
        pairs: &[GradPairFixed],
        blocks: &[(usize, &[u32])],
        columns: Option<usize>,
    ) -> Result<bool> {
        // A mixed group must agree on the execution path before allocating
        // any row arena. Basic uploads its own fixed pairs.
        if !self.resident_capable {
            return Ok(false);
        }
        if self.workers.len() == 1 {
            let mut worker = self.worker(0)?;
            // The first sampled root consumes the table before begin_tree.
            // A fallback must not retain unused speculative host data.
            worker.margin_table = margins::Table::default();
            let streaming = worker.begin(pairs, blocks, columns)?;
            return Ok(streaming);
        }
        // A tiled frontier is single-device. Keep every pending buffer live
        // for the column-sharded Basic builder if the full frontier did not fit.
        if !blocks.is_empty() {
            return Ok(false);
        }
        for i in 0..self.workers.len() {
            self.worker(i)?.begin(pairs, &[], None)?;
        }
        Ok(false)
    }
    fn stream_cached(&self, id: usize, depth: usize) -> Result<bool> {
        Ok(self
            .worker(0)?
            .stream
            .as_ref()
            .is_some_and(|s| s.cached(id, depth)))
    }
    fn resident_limits(&self, rows: usize, peak: usize) -> (usize, usize) {
        let mut range = usize::MAX;
        let mut scratch = 0;
        for worker in &self.workers {
            let Ok(w) = worker.lock() else {
                return (0, 0);
            };
            if peak > 128 && w.gpu.grid.iter().any(|&limit| peak > limit as usize) {
                return (0, 0);
            }
            range = range.min(w.gpu.max_range);
            scratch = scratch.max(resident::partition_scratch(
                &w.gpu,
                rows,
                peak,
                enabled("FB_VULKAN_MARKS", false),
            ));
        }
        (range, scratch)
    }
    fn reserve_sampled_histograms(
        &self,
        rows: usize,
        blocks: &[(usize, usize, (usize, usize), &[u32])],
    ) -> Result<bool> {
        if blocks.is_empty() || self.workers.len() != 1 {
            return Ok(true);
        }
        let mut worker = self.worker(0)?;
        if worker.sampled_cache_declined {
            return Ok(false);
        }
        // This is before quantization, row compaction and staging any root.
        // A memory decline can use the original bounded stream/Basic route.
        let result = optional_allocation((|| {
            if worker.engine.is_none() {
                worker.engine = Some(Engine::new(worker.gpu.clone(), worker.depth, worker.leaves)?);
            }
            worker.resident()?.reserve_sampled_histograms(rows, blocks)
        })())?;
        if result == Some(true) {
            return Ok(true);
        }
        if enabled("FB_VULKAN_PROFILE", false) {
            eprintln!("vk_profile sampled_histogram_reservation=declined");
        }
        worker.gpu.warn_histogram_fallback(gpu::HistogramFallback::Streaming);
        worker.sampled_cache_declined = true;
        Ok(false)
    }
    fn defer_quantization(&self, rows: usize) -> bool {
        self.resident_capable
            && (self.workers.len() == 1 || self.device_quant == Some(true))
            && self.workers.iter().all(|worker| {
                worker.lock().is_ok_and(|w| {
                    w.depth <= crate::types::MAX_DEPTH_LIMIT as usize
                        && ((1..=8).contains(&w.depth) || self.device_quant == Some(true))
                        && self
                            .device_quant
                            .unwrap_or_else(|| w.quant.prefer_device(rows))
                })
            })
    }
    fn resident_margins(&self, first: bool, work: usize) -> bool {
        if first {
            enabled("FB_VULKAN_RESIDENT_MARGINS", work >= margins::TABLE_INPUTS)
        } else {
            self.worker(0).is_ok_and(|w| w.quant.margins.is_some())
        }
    }
    fn start_margins(&self, pred: &[f32], labels: &[f32], spare: usize) -> Result<bool> {
        let mut w = self.worker(0)?;
        ensure!(w.quant.margins.is_none(), "training margins already active");
        let table_gpu = w.gpu.clone();
        let prefix = std::mem::take(&mut w.margin_table);
        let prepare = || margins::Margins::new(&table_gpu, pred, labels, spare, prefix);
        // The first sampled root needs both pipelines and the host-specific
        // exponential table. Building programs needs no row arena or queue.
        let margins = if w.engine.is_none() {
            let gpu = w.gpu.clone();
            let (depth, leaves) = (w.depth, w.leaves);
            let (engine, table) = rayon::join(|| Engine::new(gpu, depth, leaves), prepare);
            w.engine = Some(engine?);
            table?
        } else {
            let table = prepare()?;
            w.resident()?.clear_traversal();
            table
        };
        w.quant.margins = margins;
        Ok(w.quant.margins.is_some())
    }
    fn sample_margin_root(
        &self,
        rows: usize,
        threshold: u64,
        key: u64,
    ) -> Result<Option<(GradQuantizer, GradPairFixed, usize, usize)>> {
        self.sample_input(quantize::Input::Resident(rows), threshold, key)
    }
    fn end_margins(&self, pred: Option<&mut [f32]>) -> Result<()> {
        let mut w = self.worker(0)?;
        if w.quant.margins.is_some() {
            if let Some(engine) = w.engine.as_mut() {
                engine.clear_traversal();
            }
            w.quant.end_margins(pred)?;
        }
        Ok(())
    }
    fn supports_packed_logistic(&self, rows: usize) -> bool {
        self.workers.len() == 1 && self.worker(0).is_ok_and(|w| w.quant.can_sample(rows))
    }
    fn sample_logistic_root(
        &self,
        words: &[u32],
        threshold: u64,
        tree_key: u64,
    ) -> Result<Option<(GradQuantizer, GradPairFixed, usize, usize)>> {
        self.sample_input(quantize::Input::Logistic(words), threshold, tree_key)
    }
    fn sample_root(
        &self,
        pairs: &[GradPair],
        threshold: u64,
        tree_key: u64,
    ) -> Result<Option<(GradQuantizer, GradPairFixed, usize, usize)>> {
        self.sample_input(quantize::Input::Pairs(pairs), threshold, tree_key)
    }
    fn quantize_root(
        &self,
        pairs: &[GradPair],
        q: &GradQuantizer,
    ) -> Result<Option<(GradPairFixed, usize)>> {
        if self.workers.len() != 1 {
            return Ok(None);
        }
        let mut w = self.worker(0)?;
        if !w.quant.can_stage_root(pairs.len()) {
            return Ok(None);
        }
        // Histogram reservation can create the engine before the first quantization.
        let first = w.rows == 0;
        let arena = w.root_target(pairs.len())?;
        let Some((buffer, root, active)) =
            w.quant
                .run(pairs, quantize::Preparation::Scaled(q), Some(arena))?
        else {
            return Ok(None);
        };
        let quantize::Rows::Device(active) = active else {
            anyhow::bail!("missing Vulkan root rows")
        };
        w.pending = Some((buffer, Some(active)));
        w.rows = pairs.len();
        if first && enabled("FB_VULKAN_PROFILE", false) {
            eprintln!(
                "vk_profile device_quant rows={} device_root=true readback_bytes=20",
                pairs.len()
            );
        }
        Ok(Some((root, active)))
    }
    fn quantize_pairs(
        &self,
        pairs: &[GradPair],
        q: &GradQuantizer,
    ) -> Result<Option<(GradPairFixed, Vec<u64>)>> {
        let quantize = |i| -> Result<_> {
            let mut w = self.worker(i)?;
            let first = w.rows == 0;
            let (buffer, root, rows) = w
                .quant
                .run(pairs, quantize::Preparation::Scaled(q), None)?
                .context("missing Vulkan bitmap quantizer")?;
            let quantize::Rows::Bitmap(words) = rows else {
                anyhow::bail!("missing Vulkan bitmap")
            };
            w.pending = Some((buffer, None));
            w.rows = pairs.len();
            if first && enabled("FB_VULKAN_PROFILE", false) {
                eprintln!(
                    "vk_profile device_quant rows={} bitmap_bytes={} adapter={}",
                    pairs.len(),
                    words.len() * 8,
                    w.gpu.info.index
                );
            }
            Ok((root, words))
        };
        if self.workers.len() == 1 {
            if !self.worker(0)?.quant.can_run(pairs.len()) {
                return Ok(None);
            }
            return quantize(0).map(Some);
        }
        // Each adapter consumes the same masked f32 pairs and scale. Keep
        // fixed pairs local and check exact agreement before building a tree.
        (0..self.workers.len())
            .into_par_iter()
            .map(quantize)
            .try_reduce_with(|a, b| {
                ensure!(
                    a == b,
                    "Vulkan adapters disagree on quantized root or active rows"
                );
                Ok(a)
            })
            .transpose()
    }
    fn batch_roots(&self) -> bool {
        self.batch_roots
            && self
                .worker(0)
                .is_ok_and(|w| w.engine.is_some() && !w.streaming)
    }
    fn stage_root(
        &self,
        id: usize,
        data: BinSlice<'_>,
        selected: Option<&[usize]>,
        cache_shape: Option<(usize, usize)>,
        offsets: &[u32],
        rows: &[RowId],
        nodes: &[[u32; 4]],
        totals: &[GradPairFixed],
        inv_scales: [f64; 2],
        params: [f32; 3],
    ) -> Result<()> {
        self.worker(0)?.resident()?.run(
            Level {
                id,
                depth: 0,
                width: data.width().bytes(),
                data: Some(data.as_le_bytes()),
                selected,
                cache_shape,
                offsets,
                rows,
                nodes,
                totals,
                inv_scales,
                params,
            },
            true,
        )?;
        Ok(())
    }
    fn level(
        &self,
        id: usize,
        depth: usize,
        streaming: bool,
        cache_shape: Option<(usize, usize)>,
        data: Option<BinSlice<'_>>,
        selected: Option<&[usize]>,
        offsets: &[u32],
        _pairs: &[GradPairFixed],
        rows: &[RowId],
        nodes: &[[u32; 4]],
        totals: &[GradPairFixed],
        inv_scales: [f64; 2],
        params: [f32; 3],
    ) -> Result<Option<Vec<Winner>>> {
        let width = data.map_or(0, |b| b.width().bytes());
        let data = data.map(|b| b.as_le_bytes());
        let args = Level {
            id,
            depth,
            width,
            data,
            selected,
            cache_shape,
            offsets,
            rows,
            nodes,
            totals,
            inv_scales,
            params,
        };
        if self.workers.len() == 1 {
            let mut worker = self.worker(0)?;
            if streaming {
                let packets = worker
                    .stream
                    .as_mut()
                    .context("missing stream plan")?
                    .run(args)?;
                return Ok(Some(decode(packets, offsets)?));
            }
            if worker.engine.is_none() {
                return Ok(None);
            }
            return Ok(Some(decode(worker.resident()?.run(args, false)?, offsets)?));
        }
        let features = offsets.len().checked_sub(1).context("empty offsets")?;
        let count = features.min(self.workers.len());
        for i in 0..count {
            if self.worker(i)?.engine.is_none() {
                return Ok(None);
            }
        }
        let parts: Vec<_> = (0..count)
            .into_par_iter()
            .map(|i| -> Result<_> {
                let lo = i * features / count;
                let hi = (i + 1) * features / count;
                let shard: Vec<u32> = offsets[lo..=hi].iter().map(|o| o - offsets[lo]).collect();
                let slots: Vec<usize> =
                    selected.map_or_else(|| (lo..hi).collect(), |s| s[lo..hi].to_vec());
                let packets = self.worker(i)?.resident()?.run(
                    Level {
                        id,
                        depth,
                        width,
                        data,
                        selected: (depth == 0).then_some(&slots),
                        cache_shape: None,
                        offsets: &shard,
                        rows,
                        nodes,
                        totals,
                        inv_scales,
                        params,
                    },
                    false,
                )?;
                Ok((lo, decode(packets, &shard)?))
            })
            .collect::<Result<_>>()?;
        let mut winners: Vec<Winner> = vec![None; nodes.len()];
        for (lo, part) in parts {
            for (best, candidate) in winners.iter_mut().zip(part) {
                if let Some(mut c) = candidate {
                    c.feat += lo as u32;
                    if best.as_ref().is_none_or(|b| c.gain > b.gain) {
                        *best = Some(c);
                    }
                }
            }
        }
        Ok(Some(winners))
    }
    fn resident_batch(
        &self,
        blocks: &[(usize, &[u32])],
        depth: usize,
        nodes: &[[u32; 4]],
        totals: &[GradPairFixed],
        inv_scales: [f64; 2],
        params: [f32; 3],
    ) -> Result<Option<Vec<Vec<Winner>>>> {
        if self.workers.len() != 1 {
            return Ok(None);
        }
        let mut w = self.worker(0)?;
        let engine = w.resident()?;
        if depth > 0 {
            for &(id, offsets) in blocks {
                engine.run(
                    Level {
                        id,
                        depth,
                        width: 0,
                        data: None,
                        selected: None,
                        cache_shape: None,
                        offsets,
                        rows: &[],
                        nodes,
                        totals,
                        inv_scales,
                        params,
                    },
                    true,
                )?;
            }
        }
        let ids: Vec<_> = blocks.iter().map(|b| b.0).collect();
        let out = engine.finish(&ids, nodes.len())?;
        Ok(Some(
            out.into_iter()
                .zip(blocks)
                .map(|(packets, (_, offsets))| decode(packets, offsets))
                .collect::<Result<_>>()?,
        ))
    }
    fn can_chain_levels(&self) -> bool {
        self.workers.len() == 1 && enabled("FB_VULKAN_FRONTIER", true)
    }
    fn partition_and_score(
        &self,
        depth: usize,
        jobs: &[[u32; 7]],
        blocks: &[(usize, &[u32])],
        totals: &[GradPairFixed],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<Winner>>)>> {
        let mut w = self.worker(0)?;
        if w.streaming {
            return Ok(None);
        }
        let engine = w.resident()?;
        if !engine.prepare_next(depth, jobs, blocks, totals)? {
            return Ok(None);
        }
        let counts = engine.partition(depth, jobs, blocks)?;
        let winners = blocks
            .iter()
            .map(|&(id, offsets)| decode(engine.complete(id)?, offsets))
            .collect::<Result<_>>()?;
        Ok(Some((counts, winners)))
    }
    fn partition_level(&self, depth: usize, jobs: &[[u32; 7]]) -> Result<Option<Vec<u32>>> {
        if self.workers.len() != 1 {
            return Ok(None);
        }
        let mut w = self.worker(0)?;
        if w.streaming {
            return w
                .stream
                .as_mut()
                .context("no Vulkan stream")?
                .partition(depth, jobs);
        }
        Ok(Some(w.resident()?.partition(depth, jobs, &[])?))
    }
    fn update_from_rules(
        &self,
        tree: &mut [[u32; 6]],
        masks: &[u32],
        pred: &mut [f32],
    ) -> Result<bool> {
        self.worker(0)?.resident()?.apply_rules(tree, masks, pred)
    }
    fn update_from_bins(&self, tree: &mut [[u32; 6]], pred: &mut [f32]) -> Result<bool> {
        if self.workers.len() != 1 {
            return Ok(false);
        }
        let mut w = self.worker(0)?;
        let w = &mut *w;
        if let (Some(engine), Some(output)) = (&mut w.engine, w.quant.delta_buffer()) {
            let live = w.quant.margins.is_some();
            let ok = engine.traverse(tree, pred, output, live, &[])?;
            if ok {
                if let Some(m) = w.quant.margins.as_mut() {
                    m.updates += 1;
                } else {
                    w.quant.traffic.delta_bytes += (pred.len() * 4) as u64;
                }
            }
            return Ok(ok);
        }
        Ok(false)
    }
    fn device_leaf_updates(&self) -> bool {
        self.leaf_updates
    }
    fn assign_leaf_values(&self, generation: usize, leaves: &[(usize, usize, f32)]) -> Result<()> {
        ensure!(self.leaf_updates, "Vulkan leaf updates are disabled");
        let mut w = self.worker(0)?;
        let w = &mut *w;
        let engine = w
            .engine
            .as_ref()
            .context("no resident Vulkan tree for leaf update")?;
        let (rows, base) = engine
            .arena_at(generation)
            .context("Vulkan leaf row generation expired")?;
        if w.updates
            .as_ref()
            .is_none_or(|update| !update.matches(rows, w.rows))
        {
            w.updates = Some(leaf::Updates::new(&w.gpu, rows, w.rows, w.depth)?);
        }
        w.updates
            .as_mut()
            .context("missing leaf workspace")?
            .assign(&w.gpu, base, leaves)
    }
    fn finish_leaf_updates(&self, predictions: &mut [f32]) -> Result<()> {
        self.worker(0)?
            .updates
            .as_mut()
            .context("missing leaf workspace")?
            .finish(predictions)
    }
    fn partition(
        &self,
        column: BinSlice<'_>,
        rows: &mut [RowId],
        cut: u32,
        missing_left: bool,
        cat_words: &[u32],
    ) -> Result<Option<usize>> {
        if self.workers.len() == 1 || rows.len() < self.workers.len() {
            let mut w = self.worker(0)?;
            // Disk inputs can require one extra column and both row slices
            // alongside the live frontier. A failed reservation may replay
            // the level from immutable host spans. Never mask device errors.
            let result = w
                .basic()?
                .partition(column, rows, cut, missing_left, cat_words);
            return match gpu::optional_allocation(result)? {
                Some(left) => Ok(left),
                None => {
                    w.basic = None;
                    if enabled("FB_VULKAN_PROFILE", false) {
                        eprintln!("vk_profile partition_host reason=allocation");
                    }
                    Ok(None)
                }
            };
        }
        // Shard contiguous input ranges. Joining all left slices, then all
        // right slices, preserves the stable order of a single-device split.
        let chunk = rows.len().div_ceil(self.workers.len());
        let parts = rows
            .par_chunks(chunk)
            .enumerate()
            .map(|(id, input)| -> Result<_> {
                let mut shard = input.to_vec();
                let mut w = self.worker(id)?;
                let result = w
                    .basic()?
                    .partition(column, &mut shard, cut, missing_left, cat_words);
                let Some(Some(left)) = gpu::optional_allocation(result)? else {
                    w.basic = None;
                    return Ok(None);
                };
                Ok(Some((shard, left)))
            })
            .collect::<Result<Vec<_>>>()?;
        // No host rows have been changed yet. Replay the entire split if
        // any shard lacked scratch space. Device and execution errors propagate.
        let Some(parts) = parts.into_iter().collect::<Option<Vec<_>>>() else {
            return Ok(None);
        };
        let left = parts.iter().map(|(_, n)| *n).sum();
        let (mut lo, mut hi) = (0, left);
        for (part, n) in parts {
            rows[lo..lo + n].copy_from_slice(&part[..n]);
            lo += n;
            rows[hi..hi + part.len() - n].copy_from_slice(&part[n..]);
            hi += part.len() - n;
        }
        Ok(Some(left))
    }
    fn score(
        &self,
        hist: &[GradPairFixed],
        offsets: &[u32],
        total: GradPairFixed,
        inv_scales: [f64; 2],
        params: [f32; 3],
    ) -> Result<Option<Winner>> {
        self.worker(0)?
            .basic()?
            .score(hist, offsets, total, inv_scales, params)?
            .map(|p| decode_score(&p, offsets))
            .transpose()
    }
}

fn decode_score(packet: &[u8], offsets: &[u32]) -> Result<Option<crate::split::SplitCandidate>> {
    let packet: &[u8; 64] = packet
        .try_into()
        .context("invalid Vulkan score packet length")?;
    let word = |i: usize| u32::from_le_bytes(packet[i..i + 4].try_into().unwrap());
    let stat = |i: usize| i64::from_le_bytes(packet[i..i + 8].try_into().unwrap());
    let flags = word(12);
    if flags & 1 == 0 {
        return Ok(None);
    }
    let feat = word(0);
    let bin = word(4);
    let feature = feat as usize;
    ensure!(
        feature < offsets.len().saturating_sub(1),
        "invalid Vulkan score feature"
    );
    ensure!(
        offsets[feature + 1]
            .checked_sub(offsets[feature])
            .is_some_and(|width| bin <= width),
        "invalid Vulkan score bin"
    );
    Ok(Some(crate::split::SplitCandidate {
        feat,
        bin,
        gain: f32::from_bits(word(8)),
        missing_left: flags & 2 != 0,
        left: GradPairFixed {
            grad: stat(16),
            hess: stat(24),
        },
        right: GradPairFixed {
            grad: stat(32),
            hess: stat(40),
        },
        cats: None,
    }))
}
