//! Select once per column block without benchmarking or replaying a tree.
//! No device-specific table: use the actual bin widths and subgroup size.
use super::*;

pub(super) const BINS: u32 = 255;
const LANES: usize = 256;
const LARGE_LANES: usize = 2 * LANES;
pub(super) const LARGE_TILE: usize = 4 * LARGE_LANES;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Mode {
    Planar32,
    Shared64,
    Batch,
    Batch2,
    Batch2Large,
}

// Keep one dispatch stripe across tile sizes. Each lane loads its
// four samples once and reuses them for all features in that stripe.
const STRIPE: u32 = 4 * super::super::REUSE_COLUMNS as u32;
const COLUMN_BYTES: usize = BINS as usize * 16;

impl Mode {
    pub(super) fn groups(self, offsets: &[u32]) -> u32 {
        let features = offsets.len() - 1;
        match self {
            Self::Batch | Self::Batch2 | Self::Batch2Large => (features as u32).div_ceil(STRIPE),
            _ => offsets[features].div_ceil(BINS),
        }
    }
}

// Avoid choosing a new resident tile for a sparse planned frontier.
// This estimate needs only the sampled root count, even for deep trees.
pub(super) fn dense_root(rows: usize, peak_nodes: usize) -> Option<usize> {
    (rows / peak_nodes.max(1) >= TILE).then_some(rows)
}

// Avoid the wider groups when even a balanced split would leave fewer
// than one full tile per parent on average. No additional readback.
pub(super) fn child_scan_budget(jobs: &[[u32; 7]]) -> Option<usize> {
    let rows: usize = jobs.iter().map(|job| job[3] as usize / 2).sum();
    (rows >= LARGE_TILE * jobs.len().max(1)).then_some(rows)
}

// A wider group halves the number of partial histograms on dense frontiers.
// Keep the existing geometry for short stripes and sparse frontiers.
// Count only full row tiles when estimating the available parallel work.
fn large_grid(features: usize, rows: usize, subgroup: u32, threads: usize) -> bool {
    let groups = features.div_ceil(STRIPE as usize);
    let tiles = rows / LARGE_TILE;
    threads >= LARGE_LANES
        && subgroup != 0
        && features >= STRIPE.max(subgroup) as usize
        && tiles >= 2
        && tiles.saturating_mul(groups) >= subgroup as usize
}

fn batch_mode(
    offsets: &[u32],
    root_rows: Option<usize>,
    subgroup: u32,
    threads: usize,
    shared_bytes: usize,
) -> Option<Mode> {
    let features = offsets.len().saturating_sub(1);
    if features < 2 || threads < LANES || shared_bytes < 2 * COLUMN_BYTES {
        return None;
    }
    // Retain bin tiling if two typical columns already fit together.
    if offsets[features].div_ceil(features as u32) < BINS.div_ceil(2) {
        return None;
    }
    let stripes = features.div_ceil(STRIPE as usize);
    let row_tiles = root_rows.unwrap_or(0) / TILE;
    let parallel = subgroup != 0 && row_tiles.saturating_mul(stripes) >= subgroup as usize;

    // Streaming has no resident root estimate. Keep its previous layout,
    // and keep the bin-based path for small resident grids.
    if features < STRIPE.max(subgroup) as usize && !parallel {
        return None;
    }
    // Estimate shared storage per 256-lane group from the two workgroup
    // limits. This is a sizing heuristic, not measured occupancy.
    let share = shared_bytes / (threads / LANES);
    if parallel && share < 4 * COLUMN_BYTES {
        return Some(Mode::Batch2);
    }
    (shared_bytes >= 4 * COLUMN_BYTES).then_some(Mode::Batch)
}

#[derive(Default)]
pub(super) struct Narrow {
    programs: HashMap<Mode, Option<Program>>,
}

// If a subgroup has more lanes than bins in a typical column, active
// lanes tend to collide. This estimates contention without reading rows.
fn preferred(offsets: &[u32], subgroup: u32, shared64: bool) -> Option<Mode> {
    let bins = *offsets.last()?;
    let cols = (offsets.len() - 1) as u32;
    if bins == 0 || cols == 0 {
        return None;
    }
    if !shared64 || bins.div_ceil(cols) < subgroup {
        return Some(Mode::Planar32);
    }
    // With no reduction in row scans, stay on the per-feature kernel.
    (bins.div_ceil(BINS) < cols).then_some(Mode::Shared64)
}

impl Narrow {
    pub(super) fn select(
        &mut self,
        gpu: &Gpu,
        offsets: &[u32],
        root_rows: Option<usize>,
    ) -> Histogram {
        if !gpu.atomic64 || gpu.max_threads < LANES {
            return Histogram::Portable;
        }
        let batch = batch_mode(
            offsets,
            root_rows,
            gpu.subgroup_size,
            gpu.max_threads,
            gpu.shared_bytes,
        );
        // If a driver declines a new pipeline, retry the original batch
        // size when it fits, then the bin-tiled implementation.
        let retry = (batch == Some(Mode::Batch2) && gpu.shared_bytes >= 4 * COLUMN_BYTES)
            .then_some(Mode::Batch);
        for mode in [batch, retry].into_iter().flatten() {
            if self.available(gpu, mode) {
                return Histogram::Narrow(mode);
            }
        }
        preferred(offsets, gpu.subgroup_size, gpu.shared64)
            .filter(|&mode| self.available(gpu, mode))
            .map_or(Histogram::Portable, Histogram::Narrow)
    }

    pub(super) fn dense_mode(&mut self, gpu: &Gpu, features: usize, rows: usize) -> Mode {
        if large_grid(features, rows, gpu.subgroup_size, gpu.max_threads)
            && self.available(gpu, Mode::Batch2Large)
        {
            Mode::Batch2Large
        } else {
            Mode::Batch2
        }
    }

    fn available(&mut self, gpu: &Gpu, mode: Mode) -> bool {
        let program = self.programs.entry(mode).or_insert_with(|| {
            let code: &[u8] = match mode {
                Mode::Batch2Large => include_bytes!("../shaders/batch2_root.spv"),
                Mode::Batch2 => include_bytes!("../shaders/batch2.spv"),
                Mode::Batch => include_bytes!("../shaders/batch.spv"),
                Mode::Planar32 => include_bytes!("../shaders/narrow_planar.spv"),
                Mode::Shared64 => include_bytes!("../shaders/narrow_shared.spv"),
            };
            match gpu.program(code, "narrow_hist", BINDINGS) {
                Ok(p) => {
                    if super::super::enabled("FB_VULKAN_PROFILE", false) {
                        eprintln!("vk_profile histogram=narrow_hist local={mode:?} global=buffer64 subgroup={}",gpu.subgroup_size);
                    }
                    Some(p)
                }
                Err(e) => {
                    eprintln!("warning: Vulkan narrow histogram {mode:?} unavailable: {e}");
                    None
                }
            }
        });
        program.is_some()
    }

    pub(super) fn program(&self, mode: Mode) -> &Program {
        self.programs[&mode].as_ref().unwrap()
    }
}

#[cfg(test)]
#[path = "narrow_tests.rs"]
mod tests;
