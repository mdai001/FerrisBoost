//! Numeric Vulkan levels. A block owns both histogram generations and its
//! recorded commands. Blocks share gradient pairs, the partition arena and
//! temporary upload buffers within a deferred root batch.

mod narrow;
mod schedule;
mod score;
pub(super) mod special;

/// Count the entire physical cache since column sampling can grow it across trees.
pub(super) fn rule_allocations_fit(blocks: usize, limit: usize) -> bool {
    // Bins, layout, metadata, two histogram generations and winners.
    const PER_BLOCK: usize = 6;
    // Pairs, rows, counts, scratch, rules, two staging slots plus a
    // replacement, and the bounded Basic buffers retained across trees.
    const SHARED: usize = 5 + 3 + 12;
    blocks != 0 && blocks <= limit.saturating_sub(SHARED) / PER_BLOCK
}

#[test]
fn rule_allocation_limit_includes_unsampled_blocks() {
    assert!(rule_allocations_fit(3, 38));
    assert!(!rule_allocations_fit(4, 38));
    assert!(!rule_allocations_fit(3, 37));
    assert!(!rule_allocations_fit(1, 0));
    assert!(!rule_allocations_fit(usize::MAX, usize::MAX));
}
#[path = "stream.rs"]
pub(crate) mod stream;
mod traverse;

use super::gpu::{optional_allocation, Buffer, Command, Gpu, HistogramFallback, Program};
use crate::types::GradPairFixed;
use anyhow::{ensure, Context, Result};
use bytemuck::{cast_slice, cast_slice_mut};
use score::{Bucket, Scoring, Variant};
use std::collections::HashMap;
use std::sync::Arc;

const RESIDENT: &[u8] = include_bytes!("shaders/resident.spv");
const SEGMENTS: &[u8] = include_bytes!("shaders/partition_segments.spv");
const MARKS: &[u8] = include_bytes!("shaders/partition.spv");
const MARK_BYTES: usize = 17 * 4; // One prefix and sixteen membership words per tile.
pub(super) const BINDINGS: usize = 8;
const HEADER: usize = 64;
const INDIRECT: usize = 4 * 12;
const TILE: usize = 1024;
// Match partition_segments.wgsl. Limit the fused scan to one tile
// count per row handled by a lane, independent of the number of jobs.
const PART_LANES: usize = 128;
const PART_TILE: usize = PART_LANES * 4;
const MAX_FOLDED_TILES: usize = PART_LANES * 4;

pub(crate) struct Level<'a> {
    pub(crate) id: usize,
    pub(crate) depth: usize,
    pub(crate) width: usize,
    pub(crate) data: Option<&'a [u8]>,
    pub(crate) selected: Option<&'a [usize]>,
    pub(crate) cache_shape: Option<(usize, usize)>,
    pub(crate) offsets: &'a [u32],
    pub(crate) rows: &'a [u32],
    pub(crate) nodes: &'a [[u32; 4]],
    pub(crate) totals: &'a [GradPairFixed],
    pub(crate) inv_scales: [f64; 2],
    pub(crate) params: [f32; 3],
}

pub(crate) struct Engine {
    gpu: Arc<Gpu>,
    programs: Programs,
    rules: Option<special::Special>,
    scheduler: schedule::Scheduler,
    frontier: [usize; 2],
    max_depth: usize,
    blocks: HashMap<usize, Block>,
    staging: [Option<Buffer>; 2],
    traversal: Option<traverse::Traversal>,
    traversal_program: Option<Program>,
    arena: Option<Arena>,
    pairs: Option<Buffer>,
    external: bool,
    stats: Stats,
}

#[derive(Default)]
struct Stats {
    uploads: usize,
    levels: usize,
    score_submits: usize,
    partitions: usize,
    marked_blocks: usize,
    folded_blocks: usize,
    skipped_hist_bytes: usize,
    chained: usize,
    traversals: usize,
    histogram_growths: usize,
    histogram_bindings_retired: usize,
    histogram_reuses: usize,
    terminal_compact_blocks: usize,
    terminal_compact_bytes: usize,
    terminal_full_bank_grows: usize,
}

impl Drop for Engine {
    fn drop(&mut self) {
        if super::enabled("FB_VULKAN_PROFILE", false) {
            let s = &self.stats;
            self.scheduler.report();
            eprintln!("vk_profile chained_levels={}", s.chained);
            eprintln!(
                "vk_profile terminal_compact_blocks={} terminal_compact_bytes={} terminal_full_bank_grows={}",
                s.terminal_compact_blocks, s.terminal_compact_bytes, s.terminal_full_bank_grows
            );
            eprintln!(
                "vk_profile histogram_growths={} histogram_bindings_retired={} histogram_reuses={}",
                s.histogram_growths, s.histogram_bindings_retired, s.histogram_reuses
            );
            eprintln!(
                "vk_profile traffic skipped_hist_bytes={}",
                s.skipped_hist_bytes
            );
            eprintln!(
                "vk_profile traversals={} folded_blocks={}",
                s.traversals, s.folded_blocks
            );
            // Logical sizes exclude allocation alignment. External gradient
            // pairs also belong to the quantizer and must only be counted once.
            let sum = |bytes: fn(&Block) -> usize| self.blocks.values().map(bytes).sum::<usize>();
            eprintln!(
                "vk_profile resident_blocks={} bins_bytes={} hist_bytes={} meta_bytes={} winners_bytes={} rows_bytes={} pairs_bytes={} external_pairs={}",
                self.blocks.len(), sum(|b| b.bins.size),
                sum(|b| b.hist.as_ref().map_or(0, |banks| banks[0].size + banks[1].size)),
                sum(|b| b.layout.size + b.meta.size), sum(|b| b.winners.size),
                self.arena.as_ref().map_or(0, |a| a.rows.size + a.counts.size + a.partition.as_ref().map_or(0, |p| p.size)),
                self.pairs.as_ref().map_or(0, |p| p.size), self.external
            );
            eprintln!(
                "vk_profile device={} resident_submits={} upload_submits={} level_submits={} \
                 partition_submits={} marked_blocks={} score_calibration_submits={}",
                self.gpu.info.index,
                s.uploads + s.levels + s.partitions + s.score_submits + s.traversals,
                s.uploads,
                s.levels,
                s.partitions,
                s.marked_blocks,
                s.score_submits,
            );
        }
    }
}

struct Arena {
    rows: Buffer,
    counts: Buffer,
    // Partition owners execute in order before the independent scoring
    // submissions. Their barriers let them share one device-local scan.
    partition: Option<Buffer>,
    copies: HashMap<usize, Command>,
    capacity: usize,
    nrows: usize,
    active: Option<usize>,
    depth: Option<usize>,
}

// Each disjoint job can add one partial tile. Reserve count words even
// when marks are disabled. The winner buffer remains a fallback.
fn partition_tiles(rows: usize, peak: usize) -> usize {
    rows.div_ceil(PART_TILE) + peak.max(PART_LANES) - 1
}

#[test]
fn partition_tiles_reserves_disjoint_tails_at_grid_boundary() {
    // 512 rows per tile, with room for the other 127 partial jobs.
    assert_eq!(partition_tiles(512, 1), 128);
    assert_eq!(partition_tiles(513, 128), 129);
    assert_eq!(partition_tiles(513, 256), 257);
    assert_eq!(partition_tiles(10_500_000, 32), 20_635);
    let last = (65_535 - 127) * 512;
    assert_eq!(partition_tiles(last, 32), 65_535);
    assert_eq!(partition_tiles(last + 1, 32), 65_536);
}

pub(super) fn partition_scratch(gpu: &Gpu, rows: usize, peak: usize, marks: bool) -> usize {
    let tiles = partition_tiles(rows, peak);
    if rows <= PART_LANES * PART_LANES || tiles > gpu.grid[0] as usize {
        return 0;
    }
    if marks && tiles <= gpu.max_range / MARK_BYTES {
        tiles * MARK_BYTES
    } else {
        tiles * 4
    }
}

impl Arena {
    fn new(gpu: &Gpu, nrows: usize, capacity: usize) -> Result<Self> {
        let size = storage(gpu, capacity + 2 * nrows, 4)?;
        let scratch = partition_scratch(
            gpu,
            nrows,
            capacity,
            super::enabled("FB_VULKAN_MARKS", false),
        );
        Ok(Self {
            rows: gpu.buffer(size, true, false)?,
            counts: gpu.buffer(capacity * 4, false, true)?,
            partition: if scratch > 0 && scratch <= gpu.max_range {
                optional_allocation(gpu.buffer(scratch, true, false))?
            } else {
                None
            },
            copies: HashMap::new(),
            capacity,
            nrows,
            active: None,
            depth: None,
        })
    }

    // A disjoint job adds at most one partially populated tile.
    fn max_tiles(&self) -> usize {
        partition_tiles(self.nrows, self.capacity)
    }

    fn tile_eligible(&self, gpu: &Gpu) -> bool {
        partition_scratch(gpu, self.nrows, self.capacity, false) > 0
    }

    fn offset(&self, depth: usize) -> usize {
        self.capacity + (depth & 1) * self.nrows
    }

    fn copy_counts(&mut self, gpu: &Gpu, count: usize) -> Result<&Command> {
        if let std::collections::hash_map::Entry::Vacant(entry) = self.copies.entry(count) {
            let mut cmd = gpu.command()?;
            cmd.barrier();
            cmd.copy(&self.rows, &self.counts, 0, 0, count * 4)?;
            cmd.host_barrier();
            cmd.finish()?;
            entry.insert(cmd);
        }
        Ok(&self.copies[&count])
    }
}

// Validate byte counts before allocating or narrowing shader indices to u32.
fn storage(gpu: &Gpu, count: usize, stride: usize) -> Result<usize> {
    storage_size(gpu.max_range, count, stride)
}

fn storage_size(range: usize, count: usize, stride: usize) -> Result<usize> {
    let size = count
        .checked_mul(stride)
        .and_then(|n| n.checked_add(3))
        .context("Vulkan resident size overflow")?
        & !3;
    let size = size.max(4);
    ensure!(
        size <= range && size <= u32::MAX as usize,
        "Vulkan resident buffer exceeds storage range"
    );
    Ok(size)
}

#[test]
fn word_addressed_storage_includes_tail_bytes() {
    for (stride, bytes) in [(1025, 1028), (2050, 2052), (2048, 2048)] {
        assert_eq!(storage_size(bytes, 1, stride).unwrap(), bytes);
        assert!(storage_size(bytes - 1, 1, stride).is_err());
    }
    assert_eq!(storage_size(12, 4, 3).unwrap(), 12);
    assert!(storage_size(usize::MAX, usize::MAX, 2).is_err());
    assert!(storage_size(usize::MAX, 1, usize::MAX).is_err());
}

impl Engine {
    pub(crate) fn new(gpu: Arc<Gpu>, max_depth: usize, max_leaves: usize) -> Result<Self> {
        ensure!(
            gpu.fp64 && gpu.max_threads >= 128,
            "resident Vulkan unsupported"
        );
        ensure!(
            max_depth <= crate::types::MAX_DEPTH_LIMIT as usize,
            "invalid depth"
        );
        let mut frontier = [0; 2];
        for depth in 0..max_depth.max(1) {
            let nodes = 1usize << depth;
            frontier[depth & 1] = if max_leaves == 0 {
                nodes
            } else {
                nodes.min(max_leaves)
            };
        }
        Ok(Self {
            programs: Programs::new(&gpu)?,
            rules: None,
            scheduler: schedule::Scheduler::default(),
            gpu,
            frontier,
            max_depth,
            blocks: HashMap::new(),
            staging: [None, None],
            traversal: None,
            traversal_program: None,
            arena: None,
            pairs: None,
            external: false,
            stats: Stats::default(),
        })
    }

    pub(super) fn reserve_sampled_histograms(
        &mut self,
        rows: usize,
        selected: &[(usize, usize, (usize, usize), &[u32])],
    ) -> Result<bool> {
        self.ensure_arena(rows)?;
        for &(id, width, cache, offsets) in selected {
            let bins = offsets.last().copied().context("missing sampled histogram offsets")? as usize;
            let histogram_frontier =
                reserve_frontier(&self.gpu, self.max_depth, self.frontier, width, offsets);
            let mut shape = Shape::new(&self.gpu, rows, width, cache.0, Some(cache), bins, self.frontier)?;
            shape.hist = histogram_sizes(&self.gpu, bins, histogram_frontier)?;
            if self.blocks.get(&id).is_none_or(|b| !b.storage_fits(&shape)) {
                self.traversal = None;
                self.blocks.remove(&id);
                let Some(block) = optional_allocation(Block::new(&self.gpu, &shape))? else {
                    return Ok(false);
                };
                self.blocks.insert(id, block);
                continue;
            }
            let block = self.blocks.get_mut(&id).unwrap();
            if block.histogram_fits(&shape) {
                self.stats.histogram_reuses += 1;
                continue;
            }
            ensure!(block.pending.is_none(), "cannot grow a deferred Vulkan histogram");
            // All prior work has completed on this worker. Retire descriptors
            // before dropping the old banks so peak never includes both sets.
            self.stats.histogram_bindings_retired += block.retire_histograms();
            let (preferred, minimum) = growth_sizes(&self.gpu, bins, cache.1, histogram_frontier)?;
            let banks = if preferred != minimum {
                optional_allocation(allocate_histograms(&self.gpu, preferred))?
            } else {
                None
            };
            block.hist = match banks {
                Some(banks) => Some(banks),
                None => {
                    let exact = optional_allocation(allocate_histograms(&self.gpu, minimum))?;
                    if preferred != minimum && exact.is_some() {
                        self.gpu.warn_histogram_fallback(HistogramFallback::ExactCapacity);
                    }
                    exact
                }
            };
            if block.hist.is_none() {
                return Ok(false);
            }
            self.stats.histogram_growths += 1;
        }
        Ok(true)
    }

    pub(super) fn root_target(&mut self, nrows: usize) -> Result<(Buffer, usize)> {
        self.ensure_arena(nrows)?;
        let arena = self.arena.as_ref().unwrap();
        // The first partition writes generation zero. Use the opposite
        // half for the root, keeping the count scratch free.
        Ok((arena.rows.clone(), arena.offset(1)))
    }

    fn ensure_arena(&mut self, nrows: usize) -> Result<()> {
        self.staging = [None, None];
        ensure!(nrows > 0, "empty Vulkan gradient buffer");
        storage(&self.gpu, nrows, 16)?;
        if self.arena.as_ref().is_some_and(|a| a.nrows != nrows) {
            self.traversal = None;
            self.blocks.clear();
            self.arena = None;
            self.pairs = None;
        }
        if self.arena.is_none() {
            let capacity = 128.max(self.frontier[0]).max(self.frontier[1]);
            self.arena = Some(Arena::new(&self.gpu, nrows, capacity)?);
        }
        Ok(())
    }

    fn reset(&mut self, nrows: usize, external: Option<&Buffer>) -> Result<()> {
        self.ensure_arena(nrows)?;
        // Recorded descriptor sets retain the actual buffers. An external
        // buffer with the same size can be a different allocation every tree.
        let rebind = self.external != external.is_some()
            || external.is_some_and(|new| self.pairs.as_ref().is_none_or(|old| !old.same(new)));
        for block in self.blocks.values_mut() {
            block.completed = None;
            block.pending = None;
            if rebind {
                block.commands.clear();
                block.stripes.clear();
                block.partitions = Default::default();
            }
        }
        if rebind {
            self.traversal = None;
            self.pairs = external.cloned();
        }
        self.external = external.is_some();
        if let Some(arena) = &mut self.arena {
            arena.depth = None;
            arena.active = None;
        }
        Ok(())
    }

    pub(crate) fn begin(&mut self, pairs: &[GradPairFixed]) -> Result<()> {
        self.reset(pairs.len(), None)?;
        let bytes = cast_slice(GradPairFixed::flatten(pairs));
        if self.pairs.is_none() {
            self.pairs = Some(self.gpu.buffer(bytes.len(), false, false)?);
        }
        self.pairs.as_ref().unwrap().write(0, bytes)
    }

    pub(crate) fn begin_buffer(
        &mut self,
        pairs: &Buffer,
        nrows: usize,
        active: Option<usize>,
    ) -> Result<()> {
        let size = storage(&self.gpu, nrows, 16)?;
        ensure!(
            pairs.size >= size && pairs.size <= self.gpu.max_range,
            "invalid Vulkan gradient buffer"
        );
        self.reset(nrows, Some(pairs))?;
        self.arena.as_mut().unwrap().active = active;
        Ok(())
    }

    /// Partition depth d writes the rows for tree level d + 1. Both the
    /// latest generation and its immediate predecessor survive the swap.
    pub(crate) fn arena_at(&self, depth: usize) -> Option<(&Buffer, usize)> {
        let arena = self.arena.as_ref()?;
        let latest = arena.depth?;
        (depth <= latest && latest - depth <= 1).then(|| (&arena.rows, arena.offset(depth)))
    }

    pub(super) fn prepare_rules(&mut self, bytes: usize, width: usize) -> Result<()> {
        if self.rules.is_none() {
            self.rules = Some(special::Special::new(&self.gpu, bytes, width)?);
        }
        Ok(())
    }
    pub(crate) fn run(&mut self, level: Level<'_>, defer: bool) -> Result<Vec<[u8; 64]>> {
        self.run_inner(level, defer, None)
    }

    pub(super) fn run_inner(
        &mut self,
        level: Level<'_>,
        defer: bool,
        rules: Option<&crate::hist::SplitRules<'_>>,
    ) -> Result<Vec<[u8; 64]>> {
        let pairs = self
            .pairs
            .as_ref()
            .context("missing Vulkan tree gradients")?;
        let arena = self.arena.as_mut().context("missing Vulkan row arena")?;
        let id = level.id;
        let count = level.nodes.len();
        let parity = level.depth & 1;
        ensure!(
            level.depth < self.max_depth.max(1)
                && count > 0
                && count <= 1usize << level.depth
                && count <= self.frontier[parity]
                && level.totals.len() == count,
            "invalid Vulkan level frontier"
        );
        let previous = self.blocks.get(&id);
        ensure!(
            previous.is_none_or(|b| b.pending.is_none()),
            "block already deferred"
        );
        let parent_count = if level.depth == 0 {
            ensure!(
                arena.depth.is_none() && previous.is_none_or(|b| b.completed.is_none()),
                "duplicate or late Vulkan root"
            );
            0
        } else {
            let block = previous.context("missing Vulkan root block")?;
            let parent = block.completed.context("missing Vulkan parent")?;
            ensure!(
                parent.depth + 1 == level.depth
                    && block.offsets == level.offsets
                    && (level.width == 0 || level.width == block.width)
                    && level.data.is_none(),
                "Vulkan parent does not match level"
            );
            parent.count
        };
        let source = validate_rows(arena, &level, parent_count)?;
        if level.depth == 0 {
            let mut shape = Shape::root(&self.gpu, &level, arena.nrows, self.frontier, rules.is_some())?;
            if rules.is_none() && level.cache_shape.is_some() {
                let histogram_frontier =
                    reserve_frontier(&self.gpu, self.max_depth, self.frontier, level.width, level.offsets);
                let bins = level.offsets.last().copied().context("missing root histogram offsets")?;
                shape.hist = histogram_sizes(&self.gpu, bins as usize, histogram_frontier)?;
            }
            if previous.is_none_or(|b| !b.storage_fits(&shape)) {
                // Retire commands and allocations before requesting their replacements.
                self.traversal = None;
                self.staging = [None, None];
                self.blocks.remove(&id);
                self.blocks.insert(id, Block::new(&self.gpu, &shape)?);
            }
            let block = self.blocks.get_mut(&id).unwrap();
            // Plans with no stable cache identity reserve from this root.
            if !block.histogram_fits(&shape) {
                block.retire_histograms();
                block.hist = Some(allocate_histograms(&self.gpu, shape.hist)?);
            }
            block.bucket = if rules.is_none()
                && self.frontier[0].max(self.frontier[1]) >= 8
                && self.gpu.score_threads >= 128
            {
                Bucket::root(level.offsets)
            } else {
                None
            };
            if block.width != level.width {
                block.present.fill(false);
                block.max_code.fill(None);
            }
            if rules.is_some() {
                // No portable scorer or missing-value prepass is needed.
                block.upload(
                    &self.gpu,
                    &level,
                    &shape,
                    &mut self.stats,
                    &mut [None, None],
                )?;
            } else {
                // Only complete cached byte columns can bypass missing-direction
                // scoring. Keep calibration unchanged for single-group blocks.
                let paired = self.gpu.score_threads >= 128
                    && level.width == 1
                    && shape.cache.is_some()
                    && level.offsets.len() > 513
                    && level.offsets.windows(2).any(|w| w[1] - w[0] > 128);
                let scoring = &mut self.programs.scoring;
                let parallel =
                    shape.local && (scoring.cold() || (paired && block.max_code.contains(&None)));
                // Byte maxima and uploads read the same immutable source. The
                // wide-column check inside upload retains its own maxima.
                let mut maxima = if paired {
                    std::mem::take(&mut block.max_code)
                } else {
                    Vec::new()
                };
                let mut load = || {
                    let dense = paired && complete_bytes(&level, shape.stride, &mut maxima);
                    scoring.resident_variant(&self.gpu, dense)
                };
                let mut upload = || {
                    block.upload(
                        &self.gpu,
                        &level,
                        &shape,
                        &mut self.stats,
                        &mut self.staging,
                    )
                };
                let (copied, program) = if parallel {
                    rayon::join(upload, load)
                } else {
                    (upload(), load())
                };
                if paired {
                    block.max_code = maxima;
                }
                if !defer || copied.is_err() || program.is_err() {
                    self.staging = [None, None];
                }
                copied?;
                block.base_variant = program?;
            }
            let root_rows = level.nodes[0][1] as usize;
            let peak_nodes = self.frontier[0].max(self.frontier[1]);
            block.narrow_rows = narrow::dense_root(root_rows, peak_nodes);
            block.wide_batch = if block.width == 2 && block.local && self.gpu.atomic64 {
                WideBatch::plan(
                    level.offsets,
                    root_rows,
                    peak_nodes,
                    self.gpu.max_threads,
                    self.gpu.shared_bytes,
                    self.gpu.subgroup_size,
                )
            } else {
                None
            };
            if source == 0 {
                arena.active = Some(level.rows.len());
            }
        }
        let block = self.blocks.get_mut(&id).unwrap();
        let mut hist = self.programs.histogram(&self.gpu, block, false)?;
        // The chained frontier chooses independently before recording its tile size.
        if level.depth == 0 && block.local && hist == Histogram::Narrow(narrow::Mode::Batch2) {
            hist = Histogram::Narrow(self.programs.narrow.dense_mode(
                &self.gpu,
                block.offsets.len() - 1,
                level.nodes[0][1] as usize,
            ));
        }
        // The root can reserve a half-sized terminal bank for either source
        // of gradients. Always validate its layout before the last dispatch.
        let terminal = level.depth + 1 == self.max_depth;
        let bucket = block.bucket.and_then(|b| b.frontier(count));
        let (variant, tune) = self.programs.scoring.select(block.base_variant, bucket);
        let compact = terminal
            && rules.is_none()
            && block.cache.is_some()
            && tune.is_none()
            && terminal_compact_route(hist, block.base_variant, variant)
            && paired_terminal_nodes(level.nodes);
        if terminal {
            block.check_logical_level_storage(&self.gpu, arena.nrows, count)?;
            block.ensure_terminal_bank(&self.gpu, parity, count, compact, &mut self.stats)?;
        }
        block.metadata(&self.gpu, arena.nrows, &level, source, hist, terminal, compact)?;
        if let Some(spec) = rules {
            let bindings = block.bindings(pairs, arena, parity);
            let mut cmd = self.gpu.command()?;
            self.programs.record_histogram(&mut cmd, &bindings, hist)?;
            let out = self
                .rules
                .as_ref()
                .context("missing Vulkan rule programs")?
                .run(&self.gpu, &mut cmd, &bindings, &level, spec)?;
            block.completed = Some(State {
                depth: level.depth,
                count,
                source,
            });
            self.stats.levels += 1;
            return Ok(out);
        }
        if terminal
            && block.cache.is_some()
            && matches!(
                variant,
                Variant::Paired128 | Variant::Dense128 | Variant::Dense256
            )
        {
            let derived = level.nodes.iter().filter(|n| n[2] != u32::MAX).count();
            self.stats.skipped_hist_bytes +=
                derived * level.offsets.last().copied().unwrap_or(0) as usize * 16;
        }
        let key = (parity, hist, variant);
        if !block.commands.contains_key(&key) {
            let bindings = block.bindings(pairs, arena, parity);
            let cmd = self
                .programs
                .record_level(&self.gpu, &bindings, hist, variant, None)?;
            block.commands.insert(key, cmd);
        }
        let state = State {
            depth: level.depth,
            count,
            source,
        };
        block.pending = Some((key, state, tune));
        if defer {
            return Ok(Vec::new());
        }
        if self.gpu.queue_count() > 1 && hist == Histogram::Reuse {
            return self
                .finish(&[id], count)?
                .pop()
                .context("missing single Vulkan block");
        }
        self.gpu.submit(&[&block.commands[&key]])?;
        self.stats.levels += 1;
        self.complete(id)
    }

    // Streaming tiles can share scratch and alias the previous tile's
    // consumed parent. Preserve their prescribed order and packing commands.
    fn finish_stream(&mut self, order: &[usize], count: usize) -> Result<Vec<Vec<[u8; 64]>>> {
        let mut commands = Vec::with_capacity(order.len());
        for id in order {
            let block = self.blocks.get(id).context("unknown Vulkan stream tile")?;
            let (key, state, _) = block.pending.context("missing Vulkan stream tile")?;
            ensure!(state.count == count, "Vulkan tile frontier changed");
            commands.push(&block.commands[&key]);
        }
        if !commands.is_empty() {
            self.gpu.submit(&commands)?;
            self.stats.levels += 1;
        }
        order.iter().map(|&id| self.complete(id)).collect()
    }

    pub(crate) fn finish(&mut self, blocks: &[usize], count: usize) -> Result<Vec<Vec<[u8; 64]>>> {
        // Return upload capacity before the scheduler computes queue headroom.
        self.staging = [None, None];
        let commands = Vec::with_capacity(blocks.len());
        let mut seen = std::collections::HashSet::with_capacity(blocks.len());
        for id in blocks {
            ensure!(seen.insert(*id), "duplicate Vulkan batch block");
            let block = self.blocks.get(id).context("unknown Vulkan batch block")?;
            let (_, state, _) = block.pending.context("Vulkan block was not deferred")?;
            ensure!(state.count == count, "Vulkan batch count changed");
        }
        if !blocks.is_empty() {
            let arena = self.arena.as_ref().context("missing Vulkan row arena")?;
            let plan = self.scheduler.plan(
                &self.gpu,
                &mut self.programs,
                &mut self.blocks,
                arena,
                self.pairs.as_ref().unwrap(),
                blocks,
                arena.active.unwrap_or(arena.nrows),
            )?;
            self.scheduler
                .submit(&self.gpu, &self.blocks, blocks, plan, commands, false)?;
            self.stats.levels += 1;
        }
        blocks.iter().map(|&id| self.complete(id)).collect()
    }

    // Read the partition counts on device. The unused tail of each metadata
    // buffer holds the split descriptors until the preparation dispatch.
    pub(super) fn prepare_next(
        &mut self,
        depth: usize,
        jobs: &[[u32; 7]],
        blocks: &[(usize, &[u32])],
        totals: &[GradPairFixed],
    ) -> Result<bool> {
        let n = jobs.len();
        let count = 2 * n;
        let parity = (depth + 1) & 1;
        if !(1..=64).contains(&n)
            || !self.external
            || depth + 1 >= self.max_depth
            || count > self.frontier[parity]
            || blocks.is_empty()
        {
            return Ok(false);
        }
        ensure!(totals.len() == count, "invalid Vulkan child totals");
        let arena = self.arena.as_ref().context("missing Vulkan row arena")?;
        let active = arena.active.context("missing active rows")?;
        let source = arena.offset(depth);
        let max_tiles = (active / 2).div_ceil(TILE) + n;
        let tail_words = 4 + 12 * n;
        let mut seen = std::collections::HashSet::new();
        for &(id, offsets) in blocks {
            let b = self.blocks.get(&id).context("unknown Vulkan chain block")?;
            let prev = b.completed.context("missing Vulkan prior level")?;
            ensure!(
                prev.depth == depth
                    && b.pending.is_none()
                    && seen.insert(id)
                    && b.offsets == offsets
                    && jobs.iter().all(|j| (j[6] as usize) < prev.count),
                "invalid Vulkan frontier predecessor"
            );
            let before = 8 * prev.count + if depth == 0 { active } else { 0 };
            let after = 8 * count + max_tiles;
            if b.cache.is_none()
                || !b.meta.coherent()
                || HEADER + (before.max(after) + tail_words) * 4 + INDIRECT > b.meta.size
                || max_tiles > self.gpu.grid[0] as usize
                || max_tiles > (1 << 22)
                || count > self.gpu.grid[1] as usize
                || count > self.gpu.grid[2] as usize
                || count > self.gpu.grid[0] as usize
            {
                return Ok(false);
            }
        }
        if self.programs.prepare.is_none() {
            if !self.programs.try_prepare {
                return Ok(false);
            }
            self.programs.try_prepare = false;
            let Ok(p) = self.gpu.program(
                include_bytes!("shaders/frontier.spv"),
                "prepare_frontier",
                2,
            ) else {
                return Ok(false);
            };
            self.programs.prepare = Some(p);
        }
        let mut input = Vec::<u32>::with_capacity(tail_words);
        for (j, pair) in jobs.iter().zip(totals.chunks_exact(2)) {
            input.extend([j[2], j[3], j[6], 0]);
            for v in pair {
                input.extend_from_slice(cast_slice(&[v.grad, v.hess]));
            }
        }
        let terminal = depth + 2 == self.max_depth;
        input.extend([n as u32, source as u32, if terminal { 2 } else { 1 }, 0]);
        // Build all optional commands before publishing any pending block.
        // Tail writes leave both the root rows and partition tables intact.
        let mut prepared = Vec::with_capacity(blocks.len());
        // Child counts stay on the GPU. The smaller siblings can cover at
        // most half the rows in the parents that actually split.
        let scan_budget = narrow::child_scan_budget(jobs);
        let mut skipped = 0;
        for &(id, offsets) in blocks {
            let b = self.blocks.get_mut(&id).unwrap();
            let mut hist = self.programs.histogram(&self.gpu, b, false)?;
            if b.local && hist == Histogram::Narrow(narrow::Mode::Batch2) {
                if let Some(rows) = scan_budget {
                    hist = Histogram::Narrow(self.programs.narrow.dense_mode(
                        &self.gpu,
                        offsets.len() - 1,
                        rows,
                    ));
                }
            }
            let (variant, tune) = self
                .programs
                .scoring
                .select(b.base_variant, b.bucket.and_then(|x| x.frontier(count)));
            // Frontier preparation always emits two adjacent logical children.
            // Only the selected dense scorer may read their shared physical slot.
            let compact = terminal && tune.is_none() && terminal_compact_route(hist, b.base_variant, variant);
            if terminal {
                b.check_logical_level_storage(&self.gpu, arena.nrows, count)?;
                b.ensure_terminal_bank(&self.gpu, parity, count, compact, &mut self.stats)?;
            }
            input[tail_words - 2] = if compact { 3 } else if terminal { 2 } else { 1 };
            input[tail_words - 1] = hist.groups(offsets);
            // The fourth job word is private to frontier preparation.
            // Each column block may use a different row tile.
            for job in input[..tail_words - 4].chunks_exact_mut(12) {
                job[3] = hist.tile_rows() as u32;
            }
            b.meta
                .write(b.meta.size - INDIRECT - tail_words * 4, cast_slice(&input))?;
            let record = |p: &Program, bindings: &[&Buffer]| -> Result<Command> {
                let mut cmd = self.gpu.command()?;
                cmd.barrier();
                cmd.bind(p, bindings)?;
                cmd.dispatch([1, 1, 1])?;
                cmd.finish()?;
                Ok(cmd)
            };
            if let Histogram::Narrow(mode) = hist {
                if *offsets.last().unwrap() <= 64 {
                    let prepared = Histogram::PreparedNarrow(mode);
                    let slot = prepare_slot(parity, prepared);
                    if b.prepare[slot].is_none() {
                        if let Some(p) = self.programs.prepare_narrow.get_or_init(|| {
                            self.gpu
                                .program(
                                    include_bytes!("shaders/frontier.spv"),
                                    "prepare_narrow",
                                    3,
                                )
                                .ok()
                        }) {
                            b.prepare[slot] = optional_allocation(record(
                                p,
                                &[&b.meta, &arena.rows, &b.hist.as_ref().context("missing histogram reservation")?[parity]],
                            ))?;
                        }
                    }
                    if b.prepare[slot].is_some() {
                        hist = prepared;
                    }
                }
            }
            // A failed optional fuse must not disable ordinary preparation.
            if !matches!(hist, Histogram::PreparedNarrow(_)) && b.prepare[0].is_none() {
                let Some(cmd) = optional_allocation(record(
                    self.programs.prepare.as_ref().unwrap(),
                    &[&b.meta, &arena.rows],
                ))?
                else {
                    self.programs.try_prepare = false;
                    self.programs.prepare = None;
                    return Ok(false);
                };
                b.prepare[0] = Some(cmd);
            }
            if terminal
                && matches!(
                    variant,
                    Variant::Paired128 | Variant::Dense128 | Variant::Dense256
                )
            {
                skipped += n * offsets.last().copied().unwrap_or(0) as usize * 16;
            }
            let key = (parity, hist, variant);
            if !b.commands.contains_key(&key) {
                let bindings = b.bindings(self.pairs.as_ref().unwrap(), arena, parity);
                let cmd = self
                    .programs
                    .record_level(&self.gpu, &bindings, hist, variant, None)?;
                b.commands.insert(key, cmd);
            }
            prepared.push((id, key, tune));
        }
        self.stats.skipped_hist_bytes += skipped;
        for (id, key, tune) in prepared {
            self.blocks.get_mut(&id).unwrap().pending = Some((
                key,
                State {
                    depth: depth + 1,
                    count,
                    source,
                },
                tune,
            ));
        }
        Ok(true)
    }

    pub(super) fn complete(&mut self, id: usize) -> Result<Vec<[u8; 64]>> {
        let block = self.blocks.get_mut(&id).unwrap();
        let ((parity, _, _), state, tune) =
            block.pending.context("missing Vulkan level submission")?;
        let mut packets = vec![[0u8; 64]; state.count];
        block.winners.read(0, packets.as_flattened_mut())?;
        if let Some(bucket) = tune {
            let bindings = block.bindings(
                self.pairs.as_ref().unwrap(),
                self.arena.as_ref().unwrap(),
                parity,
            );
            self.programs.scoring.calibrate(
                &self.gpu,
                bucket,
                &bindings,
                &self.programs.winner,
                packets.as_flattened(),
                &mut self.stats,
            )?;
        }
        block.completed = Some(state);
        block.pending = None;
        Ok(packets)
    }

    pub(crate) fn partition(
        &mut self,
        depth: usize,
        jobs: &[[u32; 7]],
        chain: &[(usize, &[u32])],
    ) -> Result<Vec<u32>> {
        let arena = self.arena.as_mut().context("missing Vulkan row arena")?;
        let pairs = self.pairs.as_ref().context("missing Vulkan gradients")?;
        let active = arena.active.context("partition before Vulkan root")?;
        ensure!(
            !jobs.is_empty()
                && jobs.len() <= arena.capacity
                && depth < usize::BITS as usize
                && jobs.len() <= 1usize << depth
                && arena.depth == depth.checked_sub(1),
            "unexpected Vulkan partition frontier"
        );
        ensure!(
            !chain.is_empty() || self.blocks.values().all(|b| b.pending.is_none()),
            "partition before completing deferred blocks"
        );

        // Group by owner in first-use order. The destination count slot always
        // refers to the original job, even for interleaved physical blocks.
        let mut owners = Vec::<(usize, Vec<[u32; 8]>)>::new();
        let mut indices = HashMap::new();
        let mut last = 0;
        for (slot, &[id, feature, start, len, cut, missing, category]) in jobs.iter().enumerate() {
            // Chained numeric scoring uses the same word for a parent id.
            let category = if category & (1 << 31) != 0 {
                category & 0x7fff_ffff
            } else {
                0
            };
            let id = id as usize;
            let block = self
                .blocks
                .get(&id)
                .context("unknown Vulkan partition owner")?;
            let state = block.completed.context("partition before scoring")?;
            let end = start as usize + len as usize;
            ensure!(
                state.depth == depth
                    && (depth == 0 || state.source != 0)
                    && (feature as usize) < block.offsets.len() - 1
                    && (category == 0
                        || (self.rules.is_some() && category as usize <= state.count))
                    && start as usize >= last
                    && end <= active,
                "invalid Vulkan partition job"
            );
            last = end;
            let index = *indices.entry(id).or_insert_with(|| {
                owners.push((id, Vec::new()));
                owners.len() - 1
            });
            owners[index]
                .1
                .push([feature, start, len, cut, missing, slot as u32, category, 0]);
        }

        let mut routes = Vec::with_capacity(owners.len());
        let mut marked_blocks = 0;
        for (id, table) in &mut owners {
            let block = self.blocks.get_mut(id).unwrap();
            ensure!(
                table.len() <= block.completed.unwrap().count,
                "too many partition jobs"
            );
            let scratch = arena.partition.as_ref().unwrap_or(&block.winners);
            // A categorical job reads its winning mask from binding 6, so
            // the segmented variant cannot reuse that binding for tile counts.
            let categorical = table.iter().any(|job| job[6] != 0);
            let tiled = !categorical
                && arena.tile_eligible(&self.gpu)
                && arena.max_tiles() <= scratch.size / 4;
            let marked = tiled
                && self.programs.marks.is_some()
                && arena.max_tiles() <= scratch.size / MARK_BYTES;
            // Coalesce scan and scatter only on bounded jobs. Each lane reads
            // at most four counts. Empty jobs require the regular scan to write zero.
            let folded = tiled
                && !marked
                && self.external
                && table
                    .iter()
                    .all(|j| j[2] > 0 && (j[2] as usize).div_ceil(PART_TILE) <= MAX_FOLDED_TILES)
                && self.programs.prepare_fold(&self.gpu);
            let variant = if categorical {
                3
            } else if folded {
                2
            } else {
                usize::from(marked)
            };
            if block.partitions[variant].is_none() {
                let mut bindings = block.bindings(pairs, arena, 0);
                if tiled {
                    bindings[6] = scratch;
                }
                block.partitions[variant] = Some(
                    self.programs
                        .record_partition(&self.gpu, &bindings, tiled, marked, folded)?,
                );
            }
            block.partition_metadata(arena.offset(depth), table, tiled)?;
            routes.push((*id, variant));
            marked_blocks += usize::from(marked);
            self.stats.folded_blocks += usize::from(folded);
        }
        let ids: Vec<_> = chain.iter().map(|&(id, _)| id).collect();
        let plan = self.scheduler.plan(
            &self.gpu,
            &mut self.programs,
            &mut self.blocks,
            arena,
            pairs,
            &ids,
            jobs.iter().map(|j| j[3] as usize).sum(),
        )?;
        let mut commands: Vec<_> = routes
            .iter()
            .map(|&(id, variant)| self.blocks[&id].partitions[variant].as_ref().unwrap())
            .collect();
        commands.push(arena.copy_counts(&self.gpu, jobs.len())?);
        self.scheduler
            .submit(&self.gpu, &self.blocks, &ids, plan, commands, true)?;
        // A fused batch times partition and next-level scoring together.
        // It has one host wait even when multiple queues are used.
        self.stats.chained += usize::from(!chain.is_empty());
        self.stats.partitions += 1;
        self.stats.marked_blocks += marked_blocks;
        let mut counts = vec![0u32; jobs.len()];
        arena.counts.read(0, cast_slice_mut(&mut counts))?;
        arena.depth = Some(depth);
        Ok(counts)
    }
}

fn validate_rows(arena: &Arena, level: &Level<'_>, parents: usize) -> Result<usize> {
    let resident = level.rows.is_empty()
        && arena.active.is_some()
        && arena.depth == level.depth.checked_sub(1);
    let available = if resident {
        arena.active.context("missing Vulkan row generation")?
    } else {
        ensure!(
            level.rows.len() <= arena.nrows
                && level
                    .rows
                    .iter()
                    .copied()
                    .max()
                    .is_none_or(|r| (r as usize) < arena.nrows),
            "invalid Vulkan row list"
        );
        if level.depth == 0 {
            ensure!(
                arena.active.is_none_or(|n| n == level.rows.len()),
                "root row count changed"
            );
        }
        level.rows.len()
    };
    for &[start, len, parent, sibling] in level.nodes {
        if parent == u32::MAX {
            ensure!(
                start as usize + len as usize <= available,
                "invalid Vulkan node span"
            );
        } else {
            ensure!(
                (parent as usize) < parents
                    && level
                        .nodes
                        .get(sibling as usize)
                        .is_some_and(|s| s[2] == u32::MAX),
                "invalid Vulkan parent or scanned sibling"
            );
        }
    }
    Ok(if resident {
        arena.offset(level.depth.checked_sub(1).unwrap_or(1))
    } else {
        0
    })
}

struct Shape {
    stride: usize,
    columns: usize,
    offsets: usize,
    meta: usize,
    hist: [usize; 2],
    winners: usize,
    cache: Option<(usize, usize)>,
    local: bool,
}

impl Shape {
    fn root(
        gpu: &Gpu, level: &Level<'_>, rows: usize, frontier: [usize; 2], rules: bool,
    ) -> Result<Self> {
        let width = level.width;
        ensure!(matches!(width, 1 | 2), "invalid Vulkan bin width");
        let stride = rows * width;
        let data = level.data.context("missing Vulkan root columns")?;
        let physical = data.len() / stride;
        let offsets = level.offsets;
        ensure!(
            offsets.len() >= 2 && offsets[0] == 0,
            "invalid Vulkan offsets"
        );
        let features = offsets.len() - 1;
        let bins = offsets[features] as usize;
        let limit = if width == 1 { 255 } else { 65535 };
        ensure!(
            offsets
                .windows(2)
                .all(|w| w[1] >= w[0] && w[1] - w[0] <= limit),
            "invalid Vulkan feature width"
        );
        ensure!(
            data.len() == physical * stride
                && features <= physical
                && level.selected.map_or(physical, |s| s.len()) == features,
            "Vulkan columns and offsets disagree"
        );
        if let Some(selected) = level.selected {
            let mut seen = std::collections::HashSet::with_capacity(features);
            ensure!(
                selected.iter().all(|&s| s < physical && seen.insert(s)),
                "invalid Vulkan column selection"
            );
        }
        let (capacity, total) = level.cache_shape.unwrap_or((features, bins));
        ensure!(
            (level.cache_shape.is_none() || capacity == physical) && total >= bins,
            "invalid Vulkan physical cache shape"
        );
        Self::new(
            gpu, rows, width, capacity, level.cache_shape, if rules { total } else { bins }, frontier,
        ).map(|mut shape| {
            if level.selected.is_some() && level.cache_shape.is_none() {
                shape.local = false;
            }
            shape
        })
    }

    fn new(
        gpu: &Gpu, rows: usize, width: usize, capacity: usize, cache: Option<(usize, usize)>,
        bins: usize, frontier: [usize; 2],
    ) -> Result<Self> {
        let stride = rows * width;
        let peak = frontier[0].max(frontier[1]);
        let (meta, winners) = logical_level_storage(gpu.max_range, rows, capacity, peak)?;
        let columns = storage(gpu, capacity, stride)?;
        let words = if cache.is_some() {
            2 * capacity + 1
        } else {
            capacity + 1
        };
        Ok(Self {
            stride,
            columns,
            offsets: storage(gpu, words, 4)?,
            meta,
            hist: histogram_sizes(gpu, bins, frontier)?,
            winners,
            cache,
            // A compact byte block has no stable feature IDs, but its
            // contiguous columns can still live on the GPU for this tree.
            local: (cache.is_some() || width == 1)
                && !gpu.mapped_columns
                && stride % 4 == 0,
        })
    }
}

#[derive(Clone, Copy)]
struct State {
    depth: usize,
    count: usize,
    source: usize,
}

type Key = (usize, Histogram, Variant);

// The ordinary preparation references only metadata and row counts. A
// fused clear also binds the output generation, so it needs a parity key.
fn prepare_slot(parity: usize, hist: Histogram) -> usize {
    if matches!(hist, Histogram::PreparedNarrow(_)) {
        1 + parity
    } else {
        0
    }
}

// Physical slots are immutable for the lifetime of the resident cache.
// Compute their maxima only on demand. Recheck the selected logical widths
// every tree, including after permutations and when a slot is sampled again.
fn complete_bytes(level: &Level<'_>, stride: usize, maxima: &mut [Option<u16>]) -> bool {
    use rayon::prelude::*;
    let data = level.data.unwrap();
    let slots = (0..level.offsets.len() - 1).map(|i| level.selected.map_or(i, |s| s[i]));
    let missing: Vec<_> = slots
        .clone()
        .filter(|&slot| maxima[slot].is_none())
        .collect();
    if !missing.is_empty() {
        let values: Vec<_> = missing
            .par_iter()
            .map(|&slot| {
                let column = &data[slot * stride..(slot + 1) * stride];
                u16::from(*column.iter().max().unwrap())
            })
            .collect();
        for (slot, value) in missing.into_iter().zip(values) {
            maxima[slot] = Some(value);
        }
    }
    slots
        .zip(level.offsets.windows(2))
        .all(|(slot, w)| u32::from(maxima[slot].unwrap()) < w[1] - w[0])
}

fn logical_level_storage(
    range: usize, rows: usize, columns: usize, logical_nodes: usize,
) -> Result<(usize, usize)> {
    let meta = usize::try_from(crate::train::resident_metadata_bytes(rows as u128, logical_nodes as u128))?;
    let winners = storage_size(range, logical_nodes, (columns.min(512) + 1) * 64)?;
    Ok((storage_size(range, meta, 1)?, winners))
}

fn reserve_frontier(
    gpu: &Gpu, depth: usize, frontier: [usize; 2], width: usize, offsets: &[u32],
) -> [usize; 2] {
    terminal_histogram_frontier(
        depth, frontier, width, offsets, gpu.atomic64 && gpu.score_threads >= 128,
    )
}

fn terminal_histogram_frontier(
    depth: usize, mut frontier: [usize; 2], width: usize, offsets: &[u32], capable: bool,
) -> [usize; 2] {
    // Mirror the resident Paired128 root's shape check. Missing bins and
    // pipeline capability are resolved through the normal root selection.
    if depth >= 2
        && width == 1
        && capable
        && offsets.len() > 513
        && offsets.windows(2).any(|w| w[1] - w[0] > 128)
    {
        let terminal = (depth - 1) & 1;
        frontier[terminal] = frontier[terminal].min(frontier[1 - terminal]);
    }
    frontier
}

fn terminal_compact_route(hist: Histogram, base: Variant, variant: Variant) -> bool {
    base == Variant::Paired128 && variant == Variant::Paired128
        && matches!(hist, Histogram::Narrow(narrow::Mode::Batch | narrow::Mode::Batch2 | narrow::Mode::Batch2Large))
}

fn paired_terminal_nodes(nodes: &[[u32; 4]]) -> bool {
    !nodes.is_empty() && nodes.len() % 2 == 0
        && nodes.chunks_exact(2).enumerate().all(|(pair, children)| {
            let left = children[0];
            let right = children[1];
            let index = (2 * pair) as u32;
            (left[2] == u32::MAX && right[2] != u32::MAX && right[3] == index && right[..2] == [0, 0])
                || (right[2] == u32::MAX && left[2] != u32::MAX && left[3] == index + 1 && left[..2] == [0, 0])
        })
}

fn histogram_sizes(gpu: &Gpu, bins: usize, frontier: [usize; 2]) -> Result<[usize; 2]> {
    let size = |nodes| {
        let bytes = crate::train::resident_histogram_bytes(bins as u128, nodes as u128);
        storage(gpu, usize::try_from(bytes)?, 1)
    };
    Ok([size(frontier[0])?, size(frontier[1])?])
}

fn growth_sizes(
    gpu: &Gpu, bins: usize, limit: usize, frontier: [usize; 2],
) -> Result<([usize; 2], [usize; 2])> {
    let minimum = histogram_sizes(gpu, bins, frontier)?;
    // Modest headroom amortizes changing masks without committing the
    // physical maximum. Mandatory needs always get priority over slack.
    let rounded = bins.saturating_add(bins.div_ceil(16)).min(limit);
    let preferred = histogram_sizes(gpu, rounded, frontier)?;
    let chosen = if preferred.iter().sum::<usize>() <= gpu.spare_bytes() {
        preferred
    } else {
        minimum
    };
    Ok((chosen, minimum))
}

fn allocate_histograms(gpu: &Gpu, bytes: [usize; 2]) -> Result<[Buffer; 2]> {
    Ok([gpu.buffer(bytes[0], true, false)?, gpu.buffer(bytes[1], true, false)?])
}

struct Block {
    bins: Buffer,
    layout: Buffer,
    meta: Buffer,
    hist: Option<[Buffer; 2]>,
    winners: Buffer,
    offsets: Vec<u32>,
    wide_batch: Option<WideBatch>,
    narrow_rows: Option<usize>,
    width: usize,
    cache: Option<(usize, usize)>,
    present: Vec<bool>,
    max_code: Vec<Option<u16>>,
    bucket: Option<Bucket>,
    base_variant: Variant,
    local: bool,
    commands: HashMap<Key, Command>,
    stripes: HashMap<(Key, usize), schedule::Stripe>,
    misses: usize,
    prepare: [Option<Command>; 3],
    partitions: [Option<Command>; 4],
    pending: Option<(Key, State, Option<Bucket>)>,
    completed: Option<State>,
}

impl Block {
    fn preparation(&self) -> &Command {
        let ((parity, hist, _), _, _) = self.pending.unwrap();
        self.prepare[prepare_slot(parity, hist)].as_ref().unwrap()
    }

    fn new(gpu: &Gpu, shape: &Shape) -> Result<Self> {
        // If a dedicated allocation isn't available, use the original
        // coherent mapping. Never require aligned DMA for an odd stride.
        let local = if shape.local {
            optional_allocation(gpu.buffer(shape.columns, true, false))?
        } else {
            None
        };
        let (bins, local) = match local {
            Some(buffer) => (buffer, true),
            None => {
                let mapped = gpu.mapped_bins(shape.columns)?;
                if shape.local {
                    gpu.warn_histogram_fallback(HistogramFallback::MappedColumns);
                }
                (mapped, false)
            }
        };
        let hist = allocate_histograms(gpu, shape.hist)?;
        Self::with_storage(gpu, shape, bins, local, hist)
    }
    fn with_storage(
        gpu: &Gpu,
        shape: &Shape,
        bins: Buffer,
        local: bool,
        hist: [Buffer; 2],
    ) -> Result<Self> {
        Ok(Self {
            bins,
            layout: gpu.buffer(shape.offsets, false, false)?,
            meta: gpu.buffer(shape.meta, false, false)?,
            hist: Some(hist),
            winners: gpu.buffer(shape.winners, false, true)?,
            offsets: Vec::new(),
            wide_batch: None,
            narrow_rows: None,
            width: 0,
            cache: shape.cache,
            present: vec![false; shape.cache.map_or(0, |c| c.0)],
            max_code: vec![None; shape.cache.map_or(0, |c| c.0)],
            bucket: None,
            base_variant: Variant::Portable,
            local,
            commands: HashMap::new(),
            stripes: HashMap::new(),
            misses: 0,
            prepare: Default::default(),
            partitions: Default::default(),
            pending: None,
            completed: None,
        })
    }

    fn storage_fits(&self, shape: &Shape) -> bool {
        self.cache == shape.cache
            && (!self.local || shape.local)
            && self.bins.size >= shape.columns
            && self.layout.size >= shape.offsets
            && self.meta.size >= shape.meta
            && self.winners.size >= shape.winners
    }

    fn histogram_fits(&self, shape: &Shape) -> bool {
        self.hist.as_ref().is_some_and(|banks| {
            banks[0].size >= shape.hist[0] && banks[1].size >= shape.hist[1]
        })
    }

    fn retire_histograms(&mut self) -> usize {
        let retired = self.retire_histogram_bindings();
        self.hist = None;
        retired
    }

    fn check_logical_level_storage(&self, gpu: &Gpu, rows: usize, count: usize) -> Result<()> {
        let columns = self.offsets.len().checked_sub(1).context("missing level offsets")?;
        let (meta, winners) = logical_level_storage(gpu.max_range, rows, columns, count)?;
        ensure!(self.meta.size >= meta && self.winners.size >= winners,
            "resident Vulkan terminal logical buffers are undersized");
        Ok(())
    }

    fn ensure_terminal_bank(
        &mut self,
        gpu: &Gpu,
        parity: usize,
        count: usize,
        compact: bool,
        stats: &mut Stats,
    ) -> Result<()> {
        let bins = self.offsets.last().copied().context("missing terminal offsets")? as usize;
        ensure!(
            count > 0 && (!compact || count >= 2 && count % 2 == 0),
            "invalid Vulkan terminal histogram slot count"
        );
        let slots = if compact { count / 2 } else { count };
        let per_slot = storage(gpu, bins, 16)?;
        let bytes = storage(gpu, slots, bins * 16)?;
        if compact {
            stats.terminal_compact_blocks += 1;
            stats.terminal_compact_bytes += (count - slots) * per_slot;
        }
        if self.hist.as_ref().context("missing terminal histogram banks")?[parity].size >= bytes {
            return Ok(());
        }
        ensure!(!compact && self.pending.is_none(), "invalid terminal histogram reservation");
        // No earlier level needs this bank again. The other bank is the live
        // parent generation, so keep the allocation and data exactly in place.
        // Complete submissions are fenced before either terminal entry point.
        stats.histogram_bindings_retired += self.retire_histogram_bindings();
        let [first, second] = self.hist.take().unwrap();
        let (current, parent) = if parity == 0 { (first, second) } else { (second, first) };
        drop(current);
        let full = gpu.buffer(bytes, true, false).context("restore full terminal histogram bank")?;
        self.hist = Some(if parity == 0 { [full, parent] } else { [parent, full] });
        gpu.warn_histogram_fallback(HistogramFallback::FullTerminal);
        stats.terminal_full_bank_grows += 1;
        Ok(())
    }

    fn retire_histogram_bindings(&mut self) -> usize {
        let retired = self.commands.len()
            + self.stripes.len()
            + self.prepare.iter().flatten().count()
            + self.partitions.iter().flatten().count();
        self.commands.clear();
        self.stripes.clear();
        self.prepare = Default::default();
        self.partitions = Default::default();
        retired
    }

    // The shader expects logical offsets followed by the current physical
    // slots. Reuse the offsets allocation for one contiguous mapped write.
    fn write_layout(
        &mut self,
        offsets: &[u32],
        slots: impl ExactSizeIterator<Item = u32>,
    ) -> Result<()> {
        self.offsets.clear();
        self.offsets.reserve(offsets.len() + slots.len());
        self.offsets.extend_from_slice(offsets);
        self.offsets.extend(slots);
        let result = self.layout.write(0, cast_slice(&self.offsets));
        // Parent validation and scheduling consume only the logical offsets.
        self.offsets.truncate(offsets.len());
        result
    }

    fn upload(
        &mut self,
        gpu: &Gpu,
        level: &Level<'_>,
        shape: &Shape,
        stats: &mut Stats,
        scratch: &mut [Option<Buffer>; 2],
    ) -> Result<()> {
        let data = level.data.unwrap();
        let stride = shape.stride;
        let features = level.offsets.len() - 1;
        let physical = |i: usize| level.selected.map_or(i, |s| s[i]);
        let column = |slot: usize| &data[slot * stride..(slot + 1) * stride];
        self.width = level.width;
        let slots = (0..features).map(physical);
        if self.cache.is_some() {
            self.write_layout(level.offsets, slots.clone().map(|s| s as u32))?;
        } else {
            self.write_layout(level.offsets, std::iter::empty())?;
        }
        self.misses = features;
        if !self.local {
            *scratch = [None, None];
        }
        if self.cache.is_none() && !self.local {
            if level.selected.is_none() {
                self.bins.write(0, data)?;
            } else {
                for i in 0..features {
                    self.bins.write(i * stride, column(physical(i)))?;
                }
            }
            return Ok(());
        }

        // Logical bin offsets always precede the slot table. Only the column
        // loads use physical indexing, including the later partition pass.
        let missing: Vec<_> = if self.cache.is_some() {
            slots.clone().filter(|&s| !self.present[s]).collect()
        } else {
            // The compact source already carries exactly the sampled columns,
            // in histogram order. Never reuse their identity across trees.
            ensure!(
                level.selected.is_none(),
                "unexpected transient column mapping"
            );
            (0..features).collect()
        };
        self.misses = missing.len();
        if self.local {
            let mapped = self.meta.size / stride;
            let unit = super::REUSE_COLUMNS;
            // Two reuse groups amortize submission overhead when both
            // staging buffers can be filled. Keep small and wide uploads serial.
            let pipeline = self.width == 1 && missing.len() >= 2 * unit && mapped < unit;
            if !pipeline {
                *scratch = [None, None];
            }
            let [current, idle] = scratch;
            if current.is_none()
                && missing.len() > mapped
                && (self.width == 2 || missing.len() > unit)
            {
                let available = gpu.spare_bytes() / stride;
                let limit = gpu.max_range / stride;
                let batch = if pipeline
                    && missing.len() >= 4 * unit
                    && available >= 4 * unit
                    && limit >= 2 * unit
                {
                    2 * unit
                } else {
                    unit
                };
                let capacity = missing.len().min(batch).min(available).min(limit);
                if capacity > mapped {
                    *current = optional_allocation(gpu.buffer(capacity * stride, false, false))?;
                }
            }
            let capacity = current.as_ref().unwrap_or(&self.meta).size / stride;
            if pipeline
                && idle.is_none()
                && current.as_ref().is_some_and(Buffer::coherent)
                && missing.len() > capacity
                && gpu.spare_bytes() >= capacity * stride
            {
                *idle = optional_allocation(gpu.buffer(capacity * stride, false, false))?
                    .filter(Buffer::coherent);
            }
            let mut batches = missing.chunks(capacity).peekable();
            let mut ready = false;
            while let Some(chunk) = batches.next() {
                let staging = current.as_ref().unwrap_or(&self.meta);
                let mut cmd = gpu.command()?;
                if !ready {
                    for (i, &slot) in chunk.iter().enumerate() {
                        staging.write(i * stride, column(slot))?;
                    }
                }
                cmd.copy_columns(staging, &self.bins, chunk, stride)?;
                cmd.barrier();
                cmd.finish()?;
                if let (Some(next), Some(target)) = (batches.peek(), idle.as_mut()) {
                    // No queue lock is needed to fill a separate, uniquely
                    // owned mapping. Join both jobs before reusing either one.
                    let (submitted, filled) = rayon::join(
                        || gpu.submit(&[&cmd]),
                        || {
                            next.iter().enumerate().try_for_each(|(i, &slot)| {
                                target.stage_exclusive(i * stride, column(slot))
                            })
                        },
                    );
                    submitted?;
                    filled?;
                    std::mem::swap(current, idle);
                    ready = true;
                } else {
                    gpu.submit(&[&cmd])?;
                }
                stats.uploads += 1;
            }
            if !pipeline {
                *scratch = [None, None];
            }
        } else {
            for &slot in &missing {
                self.bins.write(slot * stride, column(slot))?;
            }
        }
        if self.cache.is_none() {
            return Ok(());
        }
        for slot in missing {
            self.present[slot] = true;
        }
        // The dense entry points elide missing-value scoring. Prove that
        // every selected physical column is complete, caching the maximum
        // once per immutable slot even across changes in sample order.
        if let Some(Bucket::Wide { dense, .. }) = &mut self.bucket {
            *dense = slots.zip(level.offsets.windows(2)).all(|(slot, w)| {
                let max = self.max_code[slot].get_or_insert_with(|| {
                    column(slot)
                        .chunks_exact(2)
                        .map(|b| u16::from_le_bytes([b[0], b[1]]))
                        .max()
                        .unwrap()
                });
                u32::from(*max) < w[1] - w[0]
            });
        }
        Ok(())
    }

    fn bindings<'a>(
        &'a self,
        pairs: &'a Buffer,
        arena: &'a Arena,
        parity: usize,
    ) -> [&'a Buffer; BINDINGS] {
        let hist = self.hist.as_ref().expect("reserved histogram banks");
        [
            &self.bins,
            &self.layout,
            pairs,
            &self.meta,
            &hist[parity],
            &hist[1 - parity],
            &self.winners,
            &arena.rows,
        ]
    }

    #[allow(clippy::too_many_arguments)]
    fn metadata(
        &self,
        gpu: &Gpu,
        nrows: usize,
        level: &Level<'_>,
        source: usize,
        hist: Histogram,
        terminal: bool,
        compact: bool,
    ) -> Result<()> {
        let count = level.nodes.len();
        let features = level.offsets.len() - 1;
        let bins = level.offsets[features];
        let groups = features.min(512);
        let indirect = self.meta.size - INDIRECT;
        let rows_at = HEADER + 32 * count;
        let tiles_at = rows_at + level.rows.len() * 4;
        let limit = ((indirect - tiles_at) / 4)
            .min(gpu.grid[0] as usize)
            .min(1 << 22);
        let tiles = compact_tiles(level.nodes, limit, hist.tile_rows());
        let (x, z) = if tiles.is_empty() {
            let longest = level.nodes.iter().map(|n| n[1]).max().unwrap();
            (
                longest.div_ceil(hist.tile_rows() as u32).max(1),
                count as u32,
            )
        } else {
            (tiles.len() as u32, 1)
        };
        let grids = [
            [bins.div_ceil(64), count as u32, 1],
            [x, hist.groups(level.offsets), z],
            [groups as u32, count as u32, 1],
            [count as u32, 1, 1],
        ];
        ensure!(
            grids
                .iter()
                .all(|g| g.iter().zip(gpu.grid).all(|(&n, max)| n <= max)),
            "Vulkan resident dispatch exceeds grid limits"
        );

        // Prefix words 5 and 6 are the source row offset and the packed-parent
        // flag. Resident parents are dense. Partition reuses 6 for its destination.
        let mut table = Vec::<u32>::with_capacity(16 + 8 * count);
        table.extend_from_slice(&[
            nrows as u32,
            features as u32,
            bins,
            self.width as u32,
            count as u32,
            source as u32,
            0,
            // Nonzero selects physical slots. On the last level, dense
            // scoring can consume the parent difference without saving it.
            if self.cache.is_some() {
                if compact {
                    3
                } else if terminal {
                    2
                } else {
                    1
                }
            } else {
                0
            },
        ]);
        table.extend_from_slice(cast_slice(&level.inv_scales));
        table.extend_from_slice(cast_slice(&level.params));
        table.push(if tiles.is_empty() {
            0
        } else {
            ((tiles_at - HEADER) / 4) as u32
        });
        for (node, total) in level.nodes.iter().zip(level.totals) {
            table.extend_from_slice(node);
            table.extend_from_slice(cast_slice(&[total.grad, total.hess]));
        }
        self.meta.write(0, cast_slice(&table))?;
        if !level.rows.is_empty() {
            self.meta.write(rows_at, cast_slice(level.rows))?;
        }
        if !tiles.is_empty() {
            self.meta.write(tiles_at, cast_slice(&tiles))?;
        }
        self.meta.write(indirect, cast_slice(grids.as_flattened()))
    }

    fn partition_metadata(
        &self,
        destination: usize,
        jobs: &mut [[u32; 8]],
        tiled: bool,
    ) -> Result<()> {
        // Leave prefix[4] and the original row list intact. The root shader
        // indexes its rows after the *level* node table, not the job table.
        let count = jobs.len() as u32;
        self.meta.write(6 * 4, cast_slice(&[destination as u32]))?;
        if tiled {
            let mut tiles = 0;
            for job in jobs.iter_mut() {
                job[6] = tiles;
                tiles += job[2].div_ceil(PART_TILE as u32);
                job[7] = tiles;
            }
            self.meta.write(15 * 4, cast_slice(&[count]))?;
            self.meta
                .write(self.meta.size - 24, cast_slice(&[tiles, 1, 1]))?;
        }
        self.meta.write(HEADER, cast_slice(jobs.as_flattened()))?;
        self.meta
            .write(self.meta.size - 12, cast_slice(&[count, 1, 1]))
    }
}

// Only the low eight bits hold the node index. When the list won't fit
// between the active rows and indirect arguments, use the rectangular grid.
fn compact_tiles(nodes: &[[u32; 4]], limit: usize, tile_rows: usize) -> Vec<u32> {
    if nodes.len() <= 1 || nodes.len() > 256 || limit == 0 {
        return Vec::new();
    }
    let counts = nodes.iter().map(|n| {
        if n[2] == u32::MAX {
            (n[1] as usize).div_ceil(tile_rows)
        } else {
            0
        }
    });
    let total: usize = counts.clone().sum();
    if total > limit {
        return Vec::new();
    }
    let mut tiles = Vec::with_capacity(total);
    for (node, count) in counts.enumerate() {
        tiles.extend((0..count).map(|tile| ((tile << 8) | node) as u32));
    }
    tiles
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Histogram {
    Narrow(narrow::Mode),
    PreparedNarrow(narrow::Mode),
    Portable,
    Wide,
    WideBatch(WideBatch),
    Reuse,
}

impl Histogram {
    fn tile_rows(self) -> usize {
        match self {
            Self::Narrow(narrow::Mode::Batch2Large)
            | Self::PreparedNarrow(narrow::Mode::Batch2Large) => narrow::LARGE_TILE,
            Self::WideBatch(plan) => plan.tile_rows(),
            _ => TILE,
        }
    }

    fn groups(self, offsets: &[u32]) -> u32 {
        let features = offsets.len() - 1;
        match self {
            Self::Narrow(mode) | Self::PreparedNarrow(mode) => mode.groups(offsets),
            Self::WideBatch(_) => features.div_ceil(super::REUSE_COLUMNS) as u32,
            Self::Reuse => (features.div_ceil(super::REUSE_COLUMNS) * 4) as u32,
            _ => features as u32,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum WideBatch {
    L256,
    L512,
    L1024,
}

impl WideBatch {
    // Matches the unrolled variants in build_vulkan_histograms.py.
    fn shape(self) -> (usize, usize, &'static [u8]) {
        match self {
            Self::L256 => (256, 4, include_bytes!("shaders/wide_batch256.spv")),
            Self::L512 => (512, 8, include_bytes!("shaders/wide_batch512.spv")),
            Self::L1024 => (1024, 8, include_bytes!("shaders/wide_batch1024.spv")),
        }
    }

    fn tile_rows(self) -> usize {
        let (lanes, samples, _) = self.shape();
        lanes * samples
    }

    // Select once per resident block at the root. Preserve enough independent
    // row and column tiles to cover at least one subgroup's worth of groups.
    // This is a work estimate, not a hardware occupancy measurement.
    fn plan(
        offsets: &[u32],
        rows: usize,
        peak_nodes: usize,
        threads: usize,
        shared: usize,
        subgroup: u32,
    ) -> Option<Self> {
        const BINS: usize = 1024;
        let cols = offsets.len().saturating_sub(1);
        // Each feature clears all four planes, even for a short node.
        // Estimate rows per node at the widest planned frontier using
        // the sampled root, without fetching any device partition counts.
        if rows / peak_nodes.max(1) < BINS
            || shared < BINS * 16
            || cols < super::REUSE_COLUMNS.max(subgroup as usize)
            || offsets.windows(2).any(|o| (o[1] - o[0]) as usize > BINS)
        {
            return None;
        }
        let stripes = cols.div_ceil(super::REUSE_COLUMNS);
        [Self::L1024, Self::L512, Self::L256]
            .into_iter()
            .find(|plan| {
                let (lanes, _, _) = plan.shape();
                lanes <= threads
                    && rows >= plan.tile_rows()
                    && (rows / plan.tile_rows()).saturating_mul(stripes)
                        >= (subgroup as usize).max(1)
            })
    }

    fn load(self, gpu: &Gpu) -> Option<Program> {
        let (lanes, samples, code) = self.shape();
        match gpu.program(code, "wide_hist", BINDINGS) {
            Ok(program) => {
                if super::enabled("FB_VULKAN_PROFILE", false) {
                    eprintln!("vk_profile histogram=wide_hist local=Planar32 global=buffer64 lanes={lanes} rows_per_lane={samples}");
                }
                Some(program)
            }
            Err(err) => {
                eprintln!(
                    "warning: Vulkan wide histogram unavailable, trying exact fallback: {err}"
                );
                None
            }
        }
    }
}

#[cfg(test)]
mod wide_tests;

struct Programs {
    narrow: narrow::Narrow,
    stripes: schedule::Kernels,
    prepare: Option<Program>,
    prepare_narrow: std::sync::OnceLock<Option<Program>>,
    try_prepare: bool,
    clear: Program,
    hist: Option<Program>,
    wide: Option<Program>,
    wide_batch: HashMap<WideBatch, Option<Program>>,
    reuse: Option<Program>,
    try_reuse: bool,
    scoring: Scoring,
    winner: Program,
    partition: Option<Program>,
    segments: Option<[Program; 3]>,
    folded: Option<[Program; 2]>,
    marks: Option<[Program; 3]>,
}

impl Programs {
    fn new(gpu: &Gpu) -> Result<Self> {
        let resident = |name| gpu.program(RESIDENT, name, BINDINGS);
        let (clear, winner) = rayon::join(
            || resident("level_clear"),
            || {
                if gpu.score_threads >= 128 {
                    gpu.program(score::TILED, "subgroup_winner", BINDINGS)
                        .or_else(|_| resident("level_winner"))
                } else {
                    resident("level_winner")
                }
            },
        );
        Ok(Self {
            prepare: None,
            prepare_narrow: Default::default(),
            try_prepare: true,
            stripes: schedule::Kernels::default(),
            narrow: narrow::Narrow::default(),
            clear: clear?,
            hist: None,
            wide: None,
            wide_batch: Default::default(),
            reuse: None,
            try_reuse: true,
            scoring: Scoring::new(gpu),
            winner: winner?,
            partition: None,
            segments: None,
            folded: None,
            marks: if super::enabled("FB_VULKAN_MARKS", false) {
                Self::partition_programs(gpu, MARKS).ok()
            } else {
                None
            },
        })
    }

    fn hist_program(gpu: &Gpu, entry: &str) -> Result<Program> {
        gpu.histogram_program(
            entry,
            BINDINGS,
            RESIDENT,
            include_bytes!("shaders/resident_buffer.spv"),
            (entry == "level_hist")
                .then_some(include_bytes!("shaders/resident_shared.spv").as_slice()),
        )
    }

    fn reuse_program(gpu: &Gpu, entry: &str) -> Result<Program> {
        gpu.histogram_program(
            entry,
            BINDINGS,
            include_bytes!("shaders/reuse.spv"),
            include_bytes!("shaders/reuse_buffer.spv"),
            None,
        )
    }

    fn histogram(&mut self, gpu: &Gpu, block: &Block, streaming: bool) -> Result<Histogram> {
        if block.width == 1 {
            let hist = self.narrow.select(
                gpu,
                &block.offsets,
                if streaming { None } else { block.narrow_rows },
            );
            if hist != Histogram::Portable {
                return Ok(hist);
            }
        }
        if block.width == 1 || gpu.max_threads < 256 {
            if self.hist.is_none() {
                self.hist = Some(Self::hist_program(gpu, "level_hist")?);
            }
            return Ok(Histogram::Portable);
        }
        // Stream tiles share a physical column store and also have a slot
        // table. Use independent columns for their native atomic dispatch.
        if block.local && block.offsets.len() > 2 && (!streaming || !gpu.atomic64) {
            if !streaming {
                if let Some(plan) = block.wide_batch {
                    let program = self
                        .wide_batch
                        .entry(plan)
                        .or_insert_with(|| plan.load(gpu));
                    if program.is_some() {
                        return Ok(Histogram::WideBatch(plan));
                    }
                }
            }
            if self.try_reuse {
                self.reuse = Self::reuse_program(gpu, "level_hist_reuse").ok();
                self.try_reuse = false;
            }
            if self.reuse.is_some() {
                return Ok(Histogram::Reuse);
            }
        }
        if self.wide.is_none() {
            self.wide = Some(Self::hist_program(gpu, "level_hist_r4")?);
        }
        Ok(Histogram::Wide)
    }

    fn record_histogram(
        &self,
        cmd: &mut Command,
        bindings: &[&Buffer; BINDINGS],
        hist: Histogram,
    ) -> Result<()> {
        let histogram = match hist {
            Histogram::Narrow(mode) | Histogram::PreparedNarrow(mode) => self.narrow.program(mode),
            Histogram::Portable => self.hist.as_ref().context("missing portable histogram")?,
            Histogram::WideBatch(plan) => self.wide_batch[&plan].as_ref().unwrap(),
            Histogram::Wide => self.wide.as_ref().unwrap(),
            Histogram::Reuse => self.reuse.as_ref().unwrap(),
        };
        let meta = bindings[3];
        for (i, program) in [&self.clear, histogram].into_iter().enumerate() {
            if i == 0 && matches!(hist, Histogram::PreparedNarrow(_)) {
                continue;
            }
            cmd.barrier();
            cmd.bind(program, bindings)?;
            cmd.indirect(meta, meta.size - INDIRECT + 12 * i)?;
        }
        Ok(())
    }
    fn record_level(
        &self,
        gpu: &Gpu,
        bindings: &[&Buffer; BINDINGS],
        hist: Histogram,
        variant: Variant,
        pack: Option<&Program>,
    ) -> Result<Command> {
        let mut cmd = gpu.command()?;
        self.record_histogram(&mut cmd, bindings, hist)?;
        let meta = bindings[3];
        let score = self.scoring.program(variant);
        let phases: &[(usize, &Program)] = if variant == Variant::Short {
            &[(3, score)]
        } else {
            &[(2, score), (3, &self.winner)]
        };
        for &(i, program) in phases {
            cmd.barrier();
            cmd.bind(program, bindings)?;
            cmd.indirect(meta, meta.size - INDIRECT + 12 * i)?;
        }
        if let Some(pack) = pack {
            cmd.barrier();
            cmd.clear_counter(bindings[5])?;
            cmd.barrier();
            cmd.bind(pack, bindings)?;
            // The clear dispatch covers all bins, with padding guarded by the pack shader.
            cmd.indirect(meta, meta.size - INDIRECT)?;
        }
        cmd.host_barrier();
        cmd.finish()?;
        Ok(cmd)
    }

    fn partition_programs(gpu: &Gpu, code: &[u8]) -> Result<[Program; 3]> {
        let (count, (scan, scatter)) = rayon::join(
            || gpu.program(code, "partition_count", BINDINGS),
            || {
                rayon::join(
                    || gpu.program(code, "partition_scan", BINDINGS),
                    || gpu.program(code, "level_partition", BINDINGS),
                )
            },
        );
        Ok([count?, scan?, scatter?])
    }

    fn prepare_fold(&mut self, gpu: &Gpu) -> bool {
        if self.folded.is_none() {
            let (Ok(count), Ok(scatter)) = rayon::join(
                || gpu.program(SEGMENTS, "partition_count", BINDINGS),
                || gpu.program(SEGMENTS, "partition_fold", BINDINGS),
            ) else {
                return false;
            };
            self.folded = Some([count, scatter]);
        }
        true
    }

    fn record_partition(
        &mut self,
        gpu: &Gpu,
        bindings: &[&Buffer; BINDINGS],
        tiled: bool,
        marked: bool,
        folded: bool,
    ) -> Result<Command> {
        let meta = bindings[3];
        let mut command = gpu.command()?;
        if folded {
            for program in self.folded.as_ref().unwrap() {
                command.barrier();
                command.bind(program, bindings)?;
                command.indirect(meta, meta.size - 24)?;
            }
        } else if tiled {
            let phases = if marked {
                self.marks.as_ref().unwrap()
            } else {
                if self.segments.is_none() {
                    self.segments = Some(Self::partition_programs(gpu, SEGMENTS)?);
                }
                self.segments.as_ref().unwrap()
            };
            for (program, back) in phases.iter().zip([24, 12, 24]) {
                command.barrier();
                command.bind(program, bindings)?;
                command.indirect(meta, meta.size - back)?;
            }
        } else {
            command.barrier();
            if self.partition.is_none() {
                self.partition = Some(gpu.program(RESIDENT, "level_partition", BINDINGS)?);
            }
            command.bind(
                self.partition
                    .as_ref()
                    .context("missing partition program")?,
                bindings,
            )?;
            command.indirect(meta, meta.size - 12)?;
        }
        command.finish()?;
        Ok(command)
    }
}

#[test]
#[ignore = "requires Vulkan device-local columns and two coherent staging buffers"]
fn double_buffered_upload_preserves_resampled_columns() -> Result<()> {
    let gpu = Gpu::new(0, None)?;
    const ROWS: usize = 65_540; // Aligned for copies, not a power of two.
    const COLS: usize = 12 * super::REUSE_COLUMNS + 6;
    let width = |slot: usize| 255 - slot % 7;
    let total = (0..COLS).map(width).sum::<usize>();
    let mut data = vec![0u8; COLS * ROWS];
    for (slot, column) in data.chunks_exact_mut(ROWS).enumerate() {
        for (row, code) in column.iter_mut().enumerate() {
            *code = if (row + slot) % 97 == 0 {
                255
            } else {
                ((row * 31 + slot * 17 + row / 256) % width(slot)) as u8
            };
        }
    }

    // Four chunks, then three, then a small tail and a hit-only reorder.
    // Exercise both swap parities and a stale layout of equal size.
    let cold: Vec<_> = (0..COLS).step_by(2).collect();
    let mixed: Vec<_> = (0..COLS)
        .rev()
        .filter(|&s| s % 8 == 0 || (s >= 8 && s % 2 == 1))
        .collect();
    let mut staging = [None, None];
    let mut stats = Stats::default();
    let mut cache = None;
    let mut present = vec![false; COLS];
    let mut expected = vec![0xa5u8; data.len()];
    let mut actual = expected.clone();
    for (round, selected) in [cold, mixed, vec![7, 2, 5, 1, 0, 3], vec![0, 5, 3, 7, 1, 2]]
        .into_iter()
        .enumerate()
    {
        let mut offsets = vec![0u32];
        let mut misses = 0;
        for &slot in &selected {
            offsets.push(*offsets.last().unwrap() + width(slot) as u32);
            if !present[slot] {
                let range = slot * ROWS..(slot + 1) * ROWS;
                expected[range.clone()].copy_from_slice(&data[range]);
                present[slot] = true;
                misses += 1;
            }
        }
        let level = Level {
            id: 0,
            depth: 0,
            width: 1,
            data: Some(&data),
            selected: Some(&selected),
            cache_shape: Some((COLS, total)),
            offsets: &offsets,
            rows: &[],
            nodes: &[],
            totals: &[],
            inv_scales: [1.; 2],
            params: [0.; 3],
        };
        let mut shape = Shape::root(&gpu, &level, ROWS, [1, 1], true)?;
        shape.local = true;
        if cache.is_none() {
            let block = Block::new(&gpu, &shape)?;
            ensure!(block.local, "test requires a device-local column cache");
            block.bins.write(0, &actual)?;
            cache = Some(block);
        }
        let block = cache.as_mut().unwrap();
        assert!(block.storage_fits(&shape) && block.histogram_fits(&shape));
        let before = stats.uploads;
        block.upload(&gpu, &level, &shape, &mut stats, &mut staging)?;
        assert_eq!(block.misses, misses, "round {round}");
        assert_eq!(block.present, present, "round {round}");
        if round < 2 {
            let [Some(a), Some(b)] = &staging else {
                anyhow::bail!("test requires both staging buffers to be retained");
            };
            assert!(a.coherent() && b.coherent() && !a.same(b));
            let mut shared = a.clone();
            assert!(shared.stage_exclusive(0, &[0]).is_err());
            assert_eq!(stats.uploads - before, 4 - round);
        } else {
            assert!(staging.iter().all(Option::is_none));
            assert_eq!(stats.uploads - before, usize::from(misses != 0));
        }

        // Verify logical offsets and physical slots even on a hit-only reorder.
        let mut layout = vec![0u32; offsets.len() + selected.len()];
        block.layout.read(0, cast_slice_mut(&mut layout))?;
        assert_eq!(&layout[..offsets.len()], offsets.as_slice());
        let slots: Vec<u32> = selected.iter().map(|&s| s as u32).collect();
        assert_eq!(&layout[offsets.len()..], slots.as_slice());
        actual.fill(0xff);
        block.bins.read(0, &mut actual)?;
        if let Some(i) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
            panic!(
                "round {round}, slot {}, row {}: got {}, expected {}",
                i / ROWS,
                i % ROWS,
                actual[i],
                expected[i]
            );
        }
    }
    assert!(present.iter().all(|&p| p));
    Ok(())
}

#[test]
fn complete_bytes_checks_resampled_slots_and_logical_widths() {
    let mut maxima = [None; 3];
    let mut check = |selected: &[usize], offsets: &[u32]| {
        let level = Level {
            id: 0,
            depth: 0,
            width: 1,
            data: Some(&[1, 2, 0, 255, 3, 4]),
            selected: Some(selected),
            cache_shape: Some((3, 12)),
            offsets,
            rows: &[],
            nodes: &[],
            totals: &[],
            inv_scales: [1.; 2],
            params: [0.; 3],
        };
        complete_bytes(&level, 2, &mut maxima)
    };
    assert!(check(&[2, 0], &[0, 5, 8]));
    assert!(!check(&[2, 1], &[0, 5, 260]));
    assert!(check(&[0, 2], &[0, 3, 8]));
    assert!(!check(&[0, 2], &[0, 3, 7]));
    assert_eq!(maxima, [Some(2), Some(255), Some(4)]);
}

#[test]
#[ignore = "requires a Vulkan device"]
fn sampled_histogram_growth_keeps_column_identity() -> Result<()> {
    let gpu = Gpu::new(0, None)?;
    let mut engine = Engine::new(gpu, 6, 0)?;
    let cache = (8, 2000);
    assert!(engine.reserve_sampled_histograms(64, &[(0, 1, cache, &[0, 170, 340, 513])])?);
    let block = &mut engine.blocks.get_mut(&0).unwrap();
    block.present[3] = true;
    block.max_code[3] = Some(117);
    let columns = block.bins.clone();
    assert!(engine.reserve_sampled_histograms(64, &[(0, 1, cache, &[0, 250, 500, 750, 997])])?);
    let block = &engine.blocks[&0];
    assert!(columns.same(&block.bins));
    assert!(block.present[3]);
    assert_eq!(block.max_code[3], Some(117));
    assert_eq!(engine.stats.histogram_growths, 1);
    assert!(engine.reserve_sampled_histograms(64, &[(0, 1, cache, &[0, 235, 470, 700])])?);
    assert_eq!(engine.stats.histogram_reuses, 1);
    Ok(())
}

#[test]
fn terminal_sibling_slots_preserve_logical_children() {
    const SCANNED: [u32; 4] = [0, 0, u32::MAX, u32::MAX];
    let pairs = [SCANNED, [0, 0, 9, 0], [0, 0, 7, 3], SCANNED];
    assert!(paired_terminal_nodes(&pairs));
    let mut bad = pairs;
    bad[1][3] = 3;
    assert!(!paired_terminal_nodes(&bad));
    assert!(!paired_terminal_nodes(&[SCANNED, SCANNED]));
    assert!(!paired_terminal_nodes(&pairs[..3]));
    assert!(!paired_terminal_nodes(&[]));
    let mut bad_rows = pairs;
    bad_rows[1][1] = 1;
    assert!(!paired_terminal_nodes(&bad_rows));
}

#[test]
#[ignore = "requires a Vulkan device"]
fn terminal_full_bank_restoration_preserves_parent() -> Result<()> {
    let gpu = Gpu::new(0, None)?;
    let mut shape = Shape::new(&gpu, 64, 1, 2, Some((2, 300)), 300, [2, 4])?;
    shape.hist = histogram_sizes(&gpu, 300, [2, 2])?;
    let mut block = Block::new(&gpu, &shape)?;
    block.offsets = vec![0, 150, 300];
    assert!(block.check_logical_level_storage(&gpu, 64, 4).is_ok());
    block.present[1] = true;
    let columns = block.bins.clone();
    let parent = block.hist.as_ref().unwrap()[0].clone();
    let mut stats = Stats::default();
    block.ensure_terminal_bank(&gpu, 1, 4, true, &mut stats)?;
    assert_eq!(block.hist.as_ref().unwrap()[1].size, 2 * 300 * 16);
    block.ensure_terminal_bank(&gpu, 1, 4, false, &mut stats)?;
    let banks = block.hist.as_ref().unwrap();
    assert!(banks[0].same(&parent));
    assert_eq!(banks[1].size, 4 * 300 * 16);
    assert!(block.bins.same(&columns) && block.present[1]);
    assert_eq!(stats.terminal_full_bank_grows, 1);
    // A second block can restore its bank in the same fit. Warn only once.
    let mut other = Block::new(&gpu, &shape)?;
    other.offsets = block.offsets.clone();
    other.ensure_terminal_bank(&gpu, 1, 4, false, &mut stats)?;
    assert_eq!(stats.terminal_full_bank_grows, 2);
    Ok(())
}

#[test]
fn terminal_logical_frontier_keeps_winner_and_metadata_capacity() -> Result<()> {
    let offsets: Vec<_> = (0..=637).map(|col| col * 255).collect();
    let range = 1 << 28;
    for (depth, logical, expected) in [
        (6, [16, 32], [16, 16]), (5, [16, 8], [8, 8]),
        (6, [16, 17], [16, 16]), (5, [9, 8], [8, 8]), (6, [7, 7], [7, 7]),
    ] {
        let physical = terminal_histogram_frontier(depth, logical, 1, &offsets, true);
        assert_eq!(physical, expected);
        let peak = logical[0].max(logical[1]);
        let (meta, winners) = logical_level_storage(range, 380_000, 637, peak)?;
        assert_eq!(meta as u128, crate::train::resident_metadata_bytes(380_000, peak as u128));
        let last_packet = (peak + (peak - 1) * 512 + 511) * 64;
        assert_eq!(last_packet + 64, winners);
        assert!(logical_level_storage(range, 380_000, 637, peak + 1)?.1 > winners);
        assert_eq!(terminal_histogram_frontier(depth, logical, 2, &offsets, true), logical);
        assert_eq!(terminal_histogram_frontier(depth, logical, 1, &offsets, false), logical);
    }
    let hist = Histogram::Narrow(narrow::Mode::Batch2Large);
    assert!(terminal_compact_route(hist, Variant::Paired128, Variant::Paired128));
    assert!(!terminal_compact_route(hist, Variant::Portable, Variant::Paired128));
    assert!(!terminal_compact_route(hist, Variant::Paired128, Variant::Portable));
    assert!(!terminal_compact_route(Histogram::Portable, Variant::Paired128, Variant::Paired128));
    Ok(())
}
