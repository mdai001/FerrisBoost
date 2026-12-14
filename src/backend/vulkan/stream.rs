//! Stream feature tiles through a bounded GPU histogram workspace.
//! Each tile has private metadata and winners. Parent storage either rotates
//! in traversal order or uses a 64-bin bitmap with exact integer payloads.
use super::*;

// Even a single wide column can be larger than the upload reservation.
const UPLOAD_BYTES: usize = 4 << 20;
fn upload_capacity(stride: usize, missing: usize, spare: usize) -> usize {
    let room = UPLOAD_BYTES.min(spare) & !3;
    if stride > room {
        room
    } else {
        missing.min(room / stride) * stride
    }
}

pub(crate) struct Stream {
    gpu: Arc<Gpu>,
    depth: usize,
    budget: usize,
    engine: Option<Engine>,
    layout: Option<Layout>,
    plan: HashMap<usize, Vec<Tile>>,
    columns: HashMap<usize, Columns>,
    scratch: Option<Buffer>,
    pack: Option<Program>,
}
#[derive(PartialEq)]
struct Layout {
    rows: usize,
    max_bins: usize,
    width: usize,
    counts: Vec<(usize, usize)>,
    packed: bool,
    stable_columns: bool,
}
struct Tile {
    key: usize,
    start: usize,
    end: usize,
    offsets: Vec<u32>,
}
struct Columns {
    data: Buffer,
    // Only immutable physical columns keep their identity across trees.
    maxima: Vec<Option<u32>>,
    stable: bool,
    width: usize,
}

impl Columns {
    fn upload(
        &mut self,
        gpu: &Gpu,
        level: &Level<'_>,
        rows: usize,
        stats: &mut Stats,
    ) -> Result<()> {
        let bytes = level.data.context("missing streaming columns")?;
        let stride = rows * level.width;
        ensure!(
            stride > 0 && bytes.len() % stride == 0 && self.width == level.width,
            "stream column shape changed"
        );
        let count = level.offsets.len() - 1;
        ensure!(
            level.selected.map_or(bytes.len() / stride, |s| s.len()) == count,
            "invalid streaming selection"
        );
        if !self.stable {
            self.maxima.fill(None)
        }
        let mut missing = Vec::new();
        for i in 0..count {
            let physical = level.selected.map_or(i, |slots| slots[i]);
            let slot = if self.stable { physical } else { i };
            ensure!(
                physical < bytes.len() / stride && slot < self.maxima.len(),
                "stream column index out of range"
            );
            if self.maxima[slot].is_none() {
                missing.push((slot, physical));
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        let staging = if !self.data.mapped() {
            let capacity =
                upload_capacity(stride, missing.len(), gpu.spare_bytes().min(gpu.max_range));
            ensure!(capacity > 0, "no space for Vulkan column staging");
            Some(gpu.buffer(capacity, false, false)?)
        } else {
            None
        };
        let chunk = staging
            .as_ref()
            .map_or(missing.len(), |buf| (buf.size / stride).max(1));
        for batch in missing.chunks(chunk) {
            let mut cmd = staging.as_ref().map(|_| gpu.command()).transpose()?;
            for (i, &(slot, physical)) in batch.iter().enumerate() {
                let col = &bytes[physical * stride..(physical + 1) * stride];
                if let (Some(stage), Some(command)) = (&staging, &mut cmd) {
                    // Submit each full piece before overwriting the staging area.
                    // The last piece goes through the usual batch submission.
                    let mut offset = 0;
                    while stride - offset > stage.size {
                        stage.write(0, &col[offset..offset + stage.size])?;
                        command.copy(stage, &self.data, 0, slot * stride + offset, stage.size)?;
                        command.barrier();
                        command.finish()?;
                        gpu.submit(&[command])?;
                        stats.uploads += 1;
                        *command = gpu.command()?;
                        offset += stage.size;
                    }
                    stage.write(i * stride, &col[offset..])?;
                    command.copy(
                        stage,
                        &self.data,
                        i * stride,
                        slot * stride + offset,
                        stride - offset,
                    )?;
                } else {
                    self.data.write(slot * stride, col)?;
                }
                self.maxima[slot] = Some(if level.width == 1 {
                    u32::from(*col.iter().max().unwrap())
                } else {
                    u32::from(
                        col.chunks_exact(2)
                            .map(|b| u16::from_le_bytes([b[0], b[1]]))
                            .max()
                            .unwrap(),
                    )
                });
            }
            if let Some(mut command) = cmd {
                command.barrier();
                command.finish()?;
                gpu.submit(&[&command])?;
                stats.uploads += 1;
            }
        }
        Ok(())
    }
}

impl Stream {
    pub(crate) fn new(gpu: Arc<Gpu>, depth: usize, budget: usize) -> Self {
        Self {
            gpu,
            depth,
            budget,
            engine: None,
            layout: None,
            plan: HashMap::new(),
            columns: HashMap::new(),
            scratch: None,
            pack: None,
        }
    }
    pub(crate) fn cached(&self, id: usize, depth: usize) -> bool {
        depth > 0 && self.columns.contains_key(&id)
    }
    pub(crate) fn begin(
        &mut self,
        pairs: &[GradPairFixed],
        blocks: &[(usize, &[u32])],
        columns: Option<usize>,
    ) -> Result<bool> {
        let rows = pairs.len();
        if !(2..=10).contains(&self.depth) || rows == 0 || !self.gpu.fp64 || blocks.is_empty() {
            return Ok(false);
        }
        let peak = 1usize << (self.depth - 1);
        let max_bin = blocks
            .iter()
            .flat_map(|(_, o)| o.windows(2))
            .map(|w| w[1].saturating_sub(w[0]) as usize)
            .max()
            .unwrap_or(0);
        if max_bin == 0 {
            return Ok(false);
        }
        let counts: Vec<_> = blocks
            .iter()
            .map(|&(id, o)| (id, o.len().saturating_sub(1)))
            .collect();
        if counts
            .iter()
            .any(|&(_, n)| n == 0 || storage(&self.gpu, n, 2 * rows).is_err())
        {
            return Ok(false);
        }
        let features: usize = counts.iter().map(|x| x.1).sum();
        let max_columns = counts.iter().map(|x| x.1).max().unwrap();
        // Price a complete generation, including the physical column store,
        // not just one tile. Prefer uncompressed parents when they fit. For
        // each tile count pick the smallest capacity that achieves it.
        let bound = self.budget as u128;
        let partition_bytes = partition_scratch(
            &self.gpu,
            rows,
            peak,
            super::super::enabled("FB_VULKAN_MARKS", false),
        );
        let range = self.gpu.max_range.min(u32::MAX as usize);
        let bin_limit = (range / (peak * 16)).min(self.gpu.grid[0] as usize * 64);
        let limit = (bin_limit / max_bin)
            .min(512)
            .min(max_columns)
            .min(self.gpu.grid[1] as usize);
        let mut best = None;
        for width in 1..=limit {
            let tiles: usize = counts.iter().map(|(_, n)| n.div_ceil(width)).sum();
            // Each tile retains at least three private buffers plus one
            // physical column store per block. Shared buffers also need slots.
            if tiles.saturating_mul(3).saturating_add(blocks.len()) >= self.gpu.allocation_limit() {
                continue;
            }
            let max_bins = width * max_bin;
            let dense = max_bins * peak / 2;
            // Every row can contribute at most one nonzero per feature
            // across all disjoint nodes at a given depth.
            let compact = 1 + dense.div_ceil(64) + dense.min(rows * width);
            let fixed = rows as u128 * (24 + 2 * columns.unwrap_or(features).max(features) as u128)
                + (peak * 16 * max_bins) as u128
                + tiles as u128
                    * (HEADER
                        + INDIRECT
                        + rows * 4
                        + peak * 32
                        + (width * 2 + 1) * 4
                        + (width + 1) * 64 * peak
                        + 4096 * 5) as u128
                // Round the complete physical store, not each column.
                + 3 * blocks.len() as u128
                + partition_bytes as u128 + 4096 + UPLOAD_BYTES as u128;
            for (packed, bytes) in [
                (
                    false,
                    fixed + (tiles + blocks.len() - 1) as u128 * dense as u128 * 16,
                ),
                (true, fixed + tiles as u128 * compact as u128 * 16),
            ] {
                if bytes > bound || (packed && compact >= dense) {
                    continue;
                }
                let rank = (packed, tiles, bytes, width);
                if best.is_none_or(|prior| rank < prior) {
                    best = Some(rank)
                }
            }
        }
        let Some((packed, tiles, estimate, width)) = best else {
            return Ok(false);
        };
        let max_bins = width * max_bin;
        let layout = Layout {
            rows,
            max_bins,
            width,
            counts,
            packed,
            stable_columns: columns.is_some(),
        };
        if self.layout.as_ref() != Some(&layout) {
            self.engine = None;
            self.columns.clear();
            self.scratch = None;
            self.pack = None;
            let mut engine = Engine::new(self.gpu.clone(), self.depth, 0)?;
            engine.begin(pairs)?;
            self.scratch = Some(self.gpu.buffer(peak * max_bins * 16, true, false)?);
            if packed {
                self.pack = Some(self.gpu.program(
                    include_bytes!("shaders/pack_parent.spv"),
                    "pack_parent",
                    BINDINGS,
                )?);
            }
            self.layout = Some(layout);
            self.engine = Some(engine);
            if super::super::enabled("FB_VULKAN_PROFILE", false) {
                eprintln!("vk_profile stream_tiles={tiles} tile_columns={width} packed={packed} budget_estimate={estimate} budget={} range={range}",self.budget);
            }
        } else {
            self.engine
                .as_mut()
                .context("missing stream engine")?
                .begin(pairs)?;
        }
        self.plan.clear();
        let mut key = 0;
        for &(id, offsets) in blocks {
            let mut tiles = Vec::new();
            for start in (0..offsets.len() - 1).step_by(width) {
                let end = (start + width).min(offsets.len() - 1);
                let bins = offsets[start..=end]
                    .iter()
                    .map(|&v| v - offsets[start])
                    .collect();
                tiles.push(Tile {
                    key,
                    start,
                    end,
                    offsets: bins,
                });
                key += 1;
            }
            self.plan.insert(id, tiles);
        }
        Ok(true)
    }
    pub(crate) fn run(&mut self, level: Level<'_>) -> Result<Vec<[u8; 64]>> {
        let id = level.id;
        let tiles = self.plan.get(&id).context("missing stream block")?;
        let layout = self.layout.as_ref().context("missing stream layout")?;
        let engine = self.engine.as_mut().context("missing stream engine")?;
        let gpu = &self.gpu;
        let peak = 1usize << (self.depth - 1);
        let final_level = level.depth + 1 == self.depth;
        let parity = level.depth & 1;
        let count = level.nodes.len();
        ensure!(
            count > 0
                && level.depth < self.depth
                && count <= 1 << level.depth
                && level.totals.len() == count,
            "invalid stream frontier"
        );
        let arena = engine.arena.as_mut().context("missing stream row arena")?;
        let pairs = engine.pairs.as_ref().context("missing stream gradients")?;
        let parents = engine
            .blocks
            .get(&tiles[0].key)
            .and_then(|b| b.completed)
            .map_or(0, |s| s.count);
        let source = validate_rows(arena, &level, parents)?;
        if level.depth == 0 {
            arena.active = Some(level.rows.len());
            ensure!(matches!(level.width, 1 | 2), "invalid stream width");
            let stride = layout.rows * level.width;
            let stable = layout.stable_columns
                && level
                    .cache_shape
                    .is_some_and(|(n, _)| storage(gpu, n, stride).is_ok());
            let n = if stable {
                level.cache_shape.unwrap().0
            } else {
                level.offsets.len() - 1
            };
            if !self.columns.contains_key(&id) {
                let local = !gpu.mapped_columns && stride % 4 == 0;
                // Shaders fetch u32 words even for the last byte or halfword.
                // Preserve the logical slot stride and pad only the descriptor.
                let bytes = storage(gpu, n, stride)?;
                let data = if local {
                    gpu.buffer(bytes, true, false)
                        .or_else(|_| gpu.mapped_bins(bytes))?
                } else {
                    gpu.mapped_bins(bytes)?
                };
                self.columns.insert(
                    id,
                    Columns {
                        data,
                        maxima: vec![None; n],
                        stable,
                        width: level.width,
                    },
                );
            }
            let store = self.columns.get_mut(&id).unwrap();
            ensure!(
                store.stable == stable && store.maxima.len() == n,
                "stream cache geometry changed"
            );
            store.upload(gpu, &level, layout.rows, &mut engine.stats)?;
            // The final output has no descendants. Its scratch allocation
            // can cover one end of the rotating bank on prior levels.
            // Never alias the last generation of parents: for even final
            // parity it is the left end, for odd parity the right end.
            let reuse_edge = layout.counts[0].0 == id;
            let final_parity = (self.depth - 1) & 1;
            let mut previous = None;
            for tile in tiles {
                if !engine.blocks.contains_key(&tile.key) {
                    let dense = layout.max_bins * peak / 2;
                    let width = layout.width;
                    let hist = if layout.packed {
                        let packed = 1 + dense.div_ceil(64) + dense.min(layout.rows * width);
                        [
                            self.scratch.as_ref().unwrap().clone(),
                            gpu.buffer(packed * 16, true, false)?,
                        ]
                    } else {
                        let here = match previous.take() {
                            Some(v) => v,
                            None if reuse_edge && final_parity == 0 => {
                                self.scratch.as_ref().unwrap().clone()
                            }
                            None => gpu.buffer(dense * 16, true, false)?,
                        };
                        let next = if reuse_edge
                            && final_parity == 1
                            && tile.end == level.offsets.len() - 1
                        {
                            self.scratch.as_ref().unwrap().clone()
                        } else {
                            gpu.buffer(dense * 16, true, false)?
                        };
                        previous = Some(next.clone());
                        [here, next]
                    };
                    let shape = Shape {
                        stride,
                        columns: store.data.size,
                        offsets: (width * 2 + 1) * 4,
                        meta: HEADER + INDIRECT + peak * 32 + layout.rows * 4,
                        hist: [hist[0].size, hist[1].size],
                        winners: (width + 1) * 64 * peak,
                        cache: None,
                        local: store.data.local,
                    };
                    let mut block = Block::with_storage(
                        gpu,
                        &shape,
                        store.data.clone(),
                        store.data.local,
                        hist,
                    )?;
                    // The slot table follows the logical bin offsets. One
                    // physical column allocation is shared by all tiles.
                    block.cache = Some((n, 0));
                    block.width = level.width;
                    engine.blocks.insert(tile.key, block);
                }
                let block = engine.blocks.get_mut(&tile.key).unwrap();
                block.offsets.clone_from(&tile.offsets);
                block.layout.write(0, cast_slice(&tile.offsets))?;
                let slots: Vec<_> = (tile.start..tile.end)
                    .map(|i| {
                        if stable {
                            level.selected.map_or(i, |s| s[i]) as u32
                        } else {
                            i as u32
                        }
                    })
                    .collect();
                block
                    .layout
                    .write(tile.offsets.len() * 4, cast_slice(&slots))?;
                block.bucket = Bucket::root(&tile.offsets);
                if let Some(Bucket::Wide { dense, .. }) = &mut block.bucket {
                    *dense = slots.iter().zip(tile.offsets.windows(2)).all(|(&col, o)| {
                        store.maxima[col as usize].is_some_and(|m| m < o[1] - o[0])
                    });
                }
            }
        }
        let mut order = Vec::with_capacity(tiles.len());
        for tile in tiles {
            let block = engine
                .blocks
                .get_mut(&tile.key)
                .context("missing stream root")?;
            ensure!(
                block.completed.map_or(0, |state| state.depth + 1) == level.depth,
                "stream parent generation mismatch"
            );
            let hist = engine.programs.histogram(gpu, block, true)?;
            let args = Level {
                offsets: &tile.offsets,
                ..level
            };
            // The final scratch buffer has no child consumer. Dense scoring
            // can use the sibling difference directly without storing it.
            block.metadata(gpu, layout.rows, &args, source, hist, final_level)?;
            if layout.packed && level.depth > 0 {
                block.meta.write(24, cast_slice(&[1u32]))?;
            }
            let dense = matches!(block.bucket, Some(Bucket::Wide { dense: true, .. }));
            let variant = engine.programs.scoring.stream_variant(gpu, dense);
            if final_level
                && matches!(
                    variant,
                    Variant::Paired128 | Variant::Dense128 | Variant::Dense256
                )
            {
                let derived = level.nodes.iter().filter(|n| n[2] != u32::MAX).count();
                engine.stats.skipped_hist_bytes +=
                    derived * tile.offsets.last().copied().unwrap_or(0) as usize * 16;
            }
            let key = (
                if final_level {
                    2
                } else if layout.packed {
                    0
                } else {
                    parity
                },
                hist,
                variant,
            );
            if !block.commands.contains_key(&key) {
                let mut bindings =
                    block.bindings(pairs, arena, if layout.packed { 0 } else { parity });
                if final_level {
                    bindings[4] = self.scratch.as_ref().unwrap();
                    ensure!(
                        !bindings[4].same(bindings[5]),
                        "final stream scratch aliases its parent"
                    );
                }
                let pack = if final_level {
                    None
                } else {
                    self.pack.as_ref()
                };
                let cmd = engine
                    .programs
                    .record_level(gpu, &bindings, hist, variant, pack)?;
                block.commands.insert(key, cmd);
            }
            block.pending = Some((
                key,
                State {
                    depth: level.depth,
                    count,
                    source,
                },
                None,
            ));
            order.push(tile.key);
        }
        // Each dense write may replace the preceding tile's consumed parent.
        // Reverse the tile order after swapping the two descriptor bindings.
        let reverse = !layout.packed && parity != 0;
        if reverse {
            order.reverse();
        }
        let mut parts = engine.finish_stream(&order, count)?;
        if reverse {
            parts.reverse();
        }
        let mut winners = vec![[0u8; 64]; count];
        for (tile, part) in tiles.iter().zip(parts) {
            for (dst, mut packet) in winners.iter_mut().zip(part) {
                if packet[12] & 1 == 0 {
                    continue;
                }
                let gain = |p: &[u8; 64]| f32::from_le_bytes(p[8..12].try_into().unwrap());
                if dst[12] & 1 == 0 || gain(&packet) > gain(dst) {
                    let local = u32::from_le_bytes(packet[..4].try_into().unwrap()) as usize;
                    ensure!(local < tile.end - tile.start, "invalid stream winner");
                    packet[..4].copy_from_slice(&u32::try_from(tile.start + local)?.to_le_bytes());
                    *dst = packet;
                }
            }
        }
        Ok(winners)
    }
    pub(crate) fn partition(
        &mut self,
        depth: usize,
        jobs: &[[u32; 7]],
    ) -> Result<Option<Vec<u32>>> {
        let mut remap = Vec::with_capacity(jobs.len());
        for &job in jobs {
            let mut local = job;
            let feature = job[1] as usize;
            let tile = self
                .plan
                .get(&(job[0] as usize))
                .and_then(|tiles| tiles.iter().find(|t| t.start <= feature && feature < t.end))
                .context("partition outside stream plan")?;
            local[0] = u32::try_from(tile.key)?;
            local[1] = u32::try_from(feature - tile.start)?;
            remap.push(local);
        }
        Ok(Some(
            self.engine
                .as_mut()
                .context("missing stream engine")?
                .partition(depth, &remap, &[])?,
        ))
    }
}

#[test]
fn stream_upload_respects_available_space_and_word_alignment() {
    assert_eq!(upload_capacity(8, 3, 512), 24);
    assert_eq!(upload_capacity(8, 3, 19), 16);
    assert_eq!(upload_capacity(128, 2, 63), 60);
    assert_eq!(upload_capacity(128, 2, 3), 0);
    assert_eq!(
        upload_capacity(UPLOAD_BYTES + 4, 1, usize::MAX),
        UPLOAD_BYTES
    );
}
