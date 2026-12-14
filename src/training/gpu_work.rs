//! A unit is a complete histogram for one node in one column tile.
//! Siblings stay together. Compare complete waves, then trim unused lanes.
//! Physical column residency and device limits are inputs, never borrowed.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Work {
    pub batch: usize,
    pub lanes: usize,
    pub misses: usize,
    pub redundant_rows: usize,
    pub launches: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn frontier(
    rows: usize,
    features: usize,
    bins: usize,
    nodes: usize,
    parents: usize,
    tiles: usize,
    max_batch: usize,
    max_lanes: usize,
    workspace: usize,
) -> Option<Work> {
    if features == 0 || bins < features || nodes == 0 || tiles == 0 || max_lanes == 0 {
        return None;
    }
    let slots = workspace / bins.checked_mul(16)?;
    let pairs = nodes / 2;
    let misses = pairs.saturating_sub(parents);
    // Uniform-size estimate. Real misses are normally smaller since we retain
    // the largest parents. Never use this estimate to size a device allocation.
    let redundant_rows = (rows as u128 * misses as u128).div_ceil(pairs.max(1) as u128) as usize;
    let unit = if nodes > 1 && misses < pairs { 2 } else { 1 };
    // Launch cost is in waves of independent tiles, not a time estimate.
    let mut best: Option<Work> = None;
    let mut batch = max_batch.min(nodes).min(slots);
    while batch >= unit {
        let actual = if batch == nodes {
            batch
        } else {
            batch / unit * unit
        };
        let groups = nodes.div_ceil(actual);
        let width = if groups == 1 {
            nodes
        } else {
            nodes.div_ceil(groups).next_multiple_of(unit)
        };
        let lanes = (slots / width).min(max_lanes).min(tiles);
        let tile_groups = tiles.div_ceil(lanes);
        let lanes = tiles.div_ceil(tile_groups);
        let launches = groups.checked_mul(tile_groups)?;
        // Width is the smallest legal batch for this group count. The next
        // candidate has more groups, so the first plan wins launch ties.
        if best.is_none_or(|prior| launches < prior.launches) {
            best = Some(Work {
                batch: width,
                lanes,
                misses,
                redundant_rows,
                launches,
            });
        }
        if groups == 1 || lanes == tiles.min(max_lanes) {
            break;
        }
        batch = width - 1;
    }
    best
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Depthwise {
    pub depth: u32,
    pub bins: usize,
    pub cols: usize,
    pub contributing_rows: usize,
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct PackedParents {
    pub nodes: usize,
    pub last_depth: u32,
    pub cols: usize,
    pub rows: u32,
    pub payload: u32,
    pub words: usize,
}

#[cfg(feature = "cuda")]
impl PackedParents {
    // Reinvest the savings from both banks in complete sibling batches only
    // if doing so removes a launch wave. Account for all histogram streams,
    // including the streaming fallback, as well as the resident packet windows.
    pub fn batch(
        self,
        bins: usize,
        features: usize,
        blocks: usize,
        streams: usize,
        cap: usize,
        limit: usize,
    ) -> Option<usize> {
        let dense = bins.checked_mul(cap)?.checked_mul(16)?;
        let credit = dense
            .checked_sub(self.words.checked_mul(8)?)?
            .checked_mul(2)?
            .checked_mul(blocks)?;
        let slot_bytes = bins.checked_mul(16)?.checked_add(3 * 4)?;
        let scores = features
            .checked_mul(super::SPLIT_PACKET_BYTES)?
            .checked_add(40 + super::SPLIT_PACKET_BYTES * super::SPLIT_PACKET_WINDOW_BATCHES)?;
        let per_node = slot_bytes
            .checked_mul(blocks.checked_add(streams)?)?
            .checked_add(scores.checked_mul(blocks)?)?;
        let ceiling = cap.checked_add(credit / per_node)?.min(limit);
        if ceiling <= cap {
            return None;
        }
        let work = frontier(
            self.rows as usize,
            self.cols,
            bins,
            self.nodes.checked_mul(2)?,
            self.nodes,
            blocks,
            ceiling,
            blocks,
            bins.checked_mul(16)?
                .checked_mul(ceiling)?
                .checked_mul(blocks)?,
        )?;
        (work.batch > cap).then_some(work.batch)
    }

    // A level partitions the rows. There are at most R nonzero bins per
    // feature across ALL retained nodes, including subtracted siblings.
    // Two banks keep the source generation immutable during subtraction.
    pub fn plan(
        rows: usize,
        cols: usize,
        bins: usize,
        depth: u32,
        cap: usize,
        scan_rows: usize,
    ) -> Option<Self> {
        // Uniform masking zeros gradients, but every physical row still
        // participates in device partitioning and in a cache-miss scan.
        if rows == 0 || rows > scan_rows {
            return None;
        }
        let nodes = 1usize.checked_shl(depth.saturating_sub(2))?.min(scan_rows);
        let budget = bins.checked_mul(cap)?.checked_mul(16)?;
        let dense = frontier(
            scan_rows,
            cols,
            bins,
            nodes.checked_mul(2)?,
            cap,
            1,
            cap,
            1,
            budget,
        )?;
        if dense.misses == 0 {
            return None;
        }
        // Header: one u32 bump counter per feature. Directory: one uint2
        // (mask, offset) per warp, with room for ragged feature boundaries.
        let entries = bins.div_ceil(32).checked_add(cols)?.checked_mul(nodes)?;
        let payload = entries.checked_add(cols.div_ceil(2))?.div_ceil(2);
        let pairs = payload.checked_add(rows.checked_mul(cols)?)?;
        if pairs.checked_mul(16)? > budget {
            return None;
        }
        // One directory read and write per masked group, versus the dense
        // cache and the repeated input reads of the uncached siblings.
        let traffic = (pairs as u128 * 16) + entries as u128 * 8;
        let avoided = bins as u128 * cap as u128 * 16
            + dense.redundant_rows as u128 * cols as u128 * (2 + 4 + 16);
        if traffic > avoided {
            return None;
        }
        Some(Self {
            nodes,
            last_depth: depth.saturating_sub(1),
            cols,
            rows: rows.try_into().ok()?,
            payload: payload.try_into().ok()?,
            words: pairs.checked_mul(2)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_respects_pairs_and_trims_idle_lanes() {
        let plan = |cache, slots: usize| frontier(201, 7, 33, 8, cache, 5, 8, 5, slots * 33 * 16);
        assert_eq!(
            plan(4, 32),
            Some(Work {
                batch: 8,
                lanes: 3,
                misses: 0,
                redundant_rows: 0,
                launches: 2
            })
        );
        assert_eq!(plan(3, 8).unwrap().redundant_rows, 51);
        assert!(plan(4, 1).is_none());
        assert!(frontier(2, 1, usize::MAX, 1, 0, 1, 1, 1, usize::MAX).is_none());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn packed_cache_bounds_and_fallback() {
        assert!(PackedParents::plan(16_000, 220, 220_000, 6, 16, 16_000).is_none());
        assert!(PackedParents::plan(2_000_000, 220, 220_000, 10, 16, 2_000_000).is_none());
        assert!(PackedParents::plan(16_000, 220, 220_000, 64, 16, 16_000).is_none());
        // A small mask changes payload capacity but cannot remove logical
        // parent slots. Priced scans still traverse every input row.
        let sparse = PackedParents::plan(100, 220, 220_000, 10, 16, 16_000).unwrap();
        assert_eq!((sparse.rows, sparse.nodes), (100, 256));
        let plan = PackedParents::plan(9_800, 220, 220_000, 10, 16, 16_000).unwrap();
        assert_eq!(plan.nodes, 256);
        assert!(PackedParents::plan(16_000, 220, 220_000, 10, 16, 16_000).is_none());
        let batch = plan.batch(220_000, 334, 6, 1, 16, 32).unwrap();
        assert!(batch > 16 && batch % 2 == 0);
        let cost = (220_000 * 16 + 12) * 7 + (334 * 64 + 40 + 128) * 6;
        assert!((batch - 16) * cost <= 12 * (220_000 * 16 * 16 - plan.words * 8));
        assert_eq!(plan.batch(220_000, 334, 6, 1, 16, 16), None);
        assert!(plan.words * 8 <= 220_000 * 16 * 16);
        assert!(plan.payload as usize * 2 >= 110 + (220_000usize.div_ceil(32) + 220) * 256);
    }
}
