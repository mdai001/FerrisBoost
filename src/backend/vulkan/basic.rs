//! Bounded, nonresident Vulkan operations used when the resident trainer is
//! unavailable or over budget. The shaders are checked-in SPIR-V artifacts.

use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use bytemuck::{cast_slice, cast_slice_mut};

use crate::backend::vulkan::gpu::{Buffer, Gpu, Program};
use crate::bins::BinSlice;
use crate::types::{GradPairFixed, RowId};

const TRAIN_SPV: &[u8] = include_bytes!("shaders/train_hist.spv");
const SCORE_SPV: &[u8] = include_bytes!("shaders/score.spv");
const TREE_SPV: &[u8] = include_bytes!("shaders/tree_ops.spv");
const U32_MAX: usize = u32::MAX as usize;
const HIST_BINDINGS: usize = 5;
const TREE_BINDINGS: usize = 5;
const SCORE_BINDINGS: usize = 5;

/// Reusable low-memory histogram, split scoring, and stable partition path.
pub(crate) struct Basic {
    gpu: Arc<Gpu>,
    train: Program,
    score: Option<(Program, Program)>,
    partition: Program,
    bins: Option<Buffer>,
    offsets: Option<Buffer>,
    pairs: Option<Buffer>,
    selection: Option<Buffer>,
    hist: Option<Buffer>,
    score_params: Option<Buffer>,
    score_scratch: Option<Buffer>,
    score_winner: Option<Buffer>,
    tree_params: Option<Buffer>,
    tree_rows: Option<Buffer>,
    tree_categories: Option<Buffer>,
    tree_result: Option<Buffer>,
}

impl Basic {
    pub(crate) fn new(gpu: Arc<Gpu>) -> Result<Self> {
        let train = gpu.histogram_program(
            "train_hist",
            HIST_BINDINGS,
            TRAIN_SPV,
            include_bytes!("shaders/train_hist_buffer.spv"),
            Some(include_bytes!("shaders/train_hist_shared.spv")),
        )?;
        let partition = gpu.program(TREE_SPV, "partition_rows", TREE_BINDINGS)?;
        let score = if gpu.fp64 {
            Some((
                gpu.program(SCORE_SPV, "score", SCORE_BINDINGS)?,
                gpu.program(SCORE_SPV, "score_winner", SCORE_BINDINGS)?,
            ))
        } else {
            None
        };
        Ok(Self {
            gpu,
            train,
            score,
            partition,
            bins: None,
            offsets: None,
            pairs: None,
            selection: None,
            hist: None,
            score_params: None,
            score_scratch: None,
            score_winner: None,
            tree_params: None,
            tree_rows: None,
            tree_categories: None,
            tree_result: None,
        })
    }

    fn reserve(
        gpu: &Arc<Gpu>,
        slot: &mut Option<Buffer>,
        bytes: usize,
        device_only: bool,
    ) -> Result<()> {
        let bytes = bytes
            .max(4)
            .checked_add(3)
            .context("Vulkan buffer size overflow")?
            & !3;
        ensure!(
            bytes <= gpu.max_range,
            "Vulkan buffer exceeds maxStorageBufferRange"
        );
        if slot.as_ref().is_none_or(|b| b.size < bytes) {
            *slot = Some(gpu.buffer(bytes, device_only, !device_only)?);
        }
        Ok(())
    }

    fn get(slot: &Option<Buffer>) -> Result<&Buffer> {
        slot.as_ref()
            .context("Vulkan scratch buffer was not reserved")
    }

    /// Build one histogram for each (row selection, output histogram) pair.
    /// `width` is the bin code width in bytes (one or two). When supplied,
    /// `device_pairs` replaces the host slice and gives the full column stride
    /// in rows, including rows outside the selection. Each bin holds two i64 sums;
    /// empty selections produce zero histograms without a dispatch.
    pub(crate) fn build(
        &mut self,
        bins: &[u8],
        width: usize,
        offsets: &[u32],
        pairs: &[GradPairFixed],
        targets: &mut [(&[RowId], &mut [GradPairFixed])],
        device_pairs: Option<(&Buffer, usize)>,
    ) -> Result<()> {
        ensure!(
            !offsets.is_empty() && offsets[0] == 0,
            "offsets must start at zero"
        );
        ensure!(
            offsets.windows(2).all(|w| w[0] <= w[1]),
            "offsets must be nondecreasing"
        );
        let features = offsets.len() - 1;
        let n_bins = usize::try_from(*offsets.last().context("missing final histogram offset")?)?;
        ensure!(
            width == 1 || width == 2,
            "bin width must be one or two bytes"
        );
        let rows_count = device_pairs.map_or(pairs.len(), |(_, rows)| rows);
        ensure!(
            features <= U32_MAX && rows_count <= U32_MAX,
            "Vulkan histogram dimensions exceed u32"
        );
        let cell_count = rows_count
            .checked_mul(features)
            .context("bin size overflow")?;
        ensure!(
            bins.len()
                == cell_count
                    .checked_mul(width)
                    .context("bin byte size overflow")?,
            "packed bins must contain rows × features × bin width bytes"
        );
        ensure!(
            offsets
                .windows(2)
                .all(|w| (w[1] - w[0]) <= if width == 1 { 255 } else { 65535 }),
            "feature bin count exceeds the selected bin width"
        );
        for (rows, out) in targets.iter() {
            ensure!(
                out.len() == n_bins,
                "histogram output length must match offsets"
            );
            ensure!(
                rows.len() <= U32_MAX && rows.iter().all(|&r| (r as usize) < rows_count),
                "selected row outside histogram input"
            );
        }
        let pair_bytes = rows_count
            .checked_mul(std::mem::size_of::<GradPairFixed>())
            .context("Vulkan gradient buffer size overflow")?;
        let pairs_buf = if let Some((buffer, _)) = device_pairs {
            ensure!(
                buffer.size >= pair_bytes && buffer.size <= self.gpu.max_range,
                "invalid Vulkan gradient buffer"
            );
            // The producer already owns and accounts for this allocation.
            // Release any upload scratch before reserving the other buffers.
            self.pairs = None;
            buffer
        } else {
            Self::reserve(&self.gpu, &mut self.pairs, pair_bytes, false)?;
            let buffer = Self::get(&self.pairs)?;
            buffer.write(0, cast_slice(GradPairFixed::flatten(pairs)))?;
            buffer
        };
        Self::reserve(&self.gpu, &mut self.bins, bins.len(), false)?;
        Self::reserve(&self.gpu, &mut self.offsets, offsets.len() * 4, false)?;
        let max_selected = targets
            .iter()
            .map(|(rows, _)| rows.len())
            .max()
            .unwrap_or_default();
        let selection_bytes = 28usize
            .checked_add(max_selected.checked_mul(4).context("selection overflow")?)
            .context("selection overflow")?;
        Self::reserve(&self.gpu, &mut self.selection, selection_bytes, false)?;
        Self::reserve(
            &self.gpu,
            &mut self.hist,
            n_bins.checked_mul(16).context("histogram overflow")?,
            false,
        )?;
        let (bins_buf, offsets_buf, sel_buf, hist_buf) = (
            Self::get(&self.bins)?,
            Self::get(&self.offsets)?,
            Self::get(&self.selection)?,
            Self::get(&self.hist)?,
        );
        bins_buf.write(0, bins)?;
        offsets_buf.write(0, cast_slice(offsets))?;
        for (rows, output) in targets.iter_mut() {
            if n_bins == 0 {
                continue;
            }
            if rows.is_empty() {
                output.fill(GradPairFixed::default());
                continue;
            }
            let gx = u32::try_from(rows.len().div_ceil(1024))?.min(self.gpu.grid[0]);
            let gy = u32::try_from(features.max(1))?.min(self.gpu.grid[1]);
            ensure!(gx > 0 && gy > 0, "device reports an empty compute grid");
            let mut header = [0u32; 7];
            header[0] = gx;
            header[1] = gy;
            header[2] = 1;
            header[3] = u32::try_from(rows.len())?;
            header[4] = u32::try_from(rows_count)?;
            header[5] = u32::try_from(features)?;
            header[6] = width as u32;
            sel_buf.write(0, cast_slice(&header))?;
            if !rows.is_empty() {
                sel_buf.write(28, cast_slice(rows))?;
            }
            let zeros = vec![0u8; n_bins * 16];
            hist_buf.write(0, &zeros)?;
            let mut cmd = self.gpu.command()?;
            cmd.host_barrier();
            cmd.bind(
                &self.train,
                &[bins_buf, offsets_buf, pairs_buf, sel_buf, hist_buf],
            )?;
            cmd.dispatch([gx, gy, 1])?;
            cmd.host_barrier();
            cmd.finish()?;
            self.gpu.submit(&[&cmd])?;
            let mut words = vec![
                0i64;
                n_bins
                    .checked_mul(2)
                    .context("histogram word count overflow")?
            ];
            hist_buf.read(0, cast_slice_mut(&mut words))?;
            for (pair, values) in output.iter_mut().zip(words.chunks_exact(2)) {
                pair.grad = values[0];
                pair.hess = values[1];
            }
        }
        Ok(())
    }

    /// Score numeric cuts on the device. Devices without FP64 use the caller's
    /// host scorer. The winner is returned as the shader's 64-byte ABI packet.
    pub(crate) fn score(
        &mut self,
        hist: &[GradPairFixed],
        offsets: &[u32],
        total: GradPairFixed,
        inv_scales: [f64; 2],
        params: [f32; 3],
    ) -> Result<Option<[u8; 64]>> {
        let Some((score, winner)) = self.score.clone() else {
            return Ok(None);
        };
        ensure!(hist.len() <= U32_MAX, "histogram exceeds u32 indexing");
        ensure!(
            !offsets.is_empty()
                && offsets[0] == 0
                && offsets.last().copied() == Some(hist.len() as u32),
            "offsets must span the histogram"
        );
        ensure!(
            offsets.windows(2).all(|w| w[0] <= w[1]),
            "offsets must be nondecreasing"
        );
        let groups = (offsets.len() - 1).clamp(1, 512);
        Self::reserve(&self.gpu, &mut self.score_params, 48, false)?;
        Self::reserve(&self.gpu, &mut self.hist, hist.len() * 16, false)?;
        Self::reserve(&self.gpu, &mut self.offsets, offsets.len() * 4, false)?;
        Self::reserve(&self.gpu, &mut self.score_scratch, groups * 64, false)?;
        Self::reserve(&self.gpu, &mut self.score_winner, 64, false)?;
        let mut parameter_words = [0u32; 12];
        parameter_words[0..4].copy_from_slice(cast_slice(&[total.grad, total.hess]));
        parameter_words[4..8].copy_from_slice(cast_slice(&inv_scales));
        parameter_words[8..11].copy_from_slice(cast_slice(&params));
        parameter_words[11] = (offsets.len() - 1) as u32;
        let p = Self::get(&self.score_params)?;
        let h = Self::get(&self.hist)?;
        let o = Self::get(&self.offsets)?;
        let s = Self::get(&self.score_scratch)?;
        let w = Self::get(&self.score_winner)?;
        p.write(0, cast_slice(&parameter_words))?;
        h.write(0, cast_slice(GradPairFixed::flatten(hist)))?;
        o.write(0, cast_slice(offsets))?;
        let mut cmd = self.gpu.command()?;
        cmd.host_barrier();
        cmd.bind(&score, &[p, h, o, s, w])?;
        let gx = groups.min(self.gpu.grid[0] as usize).max(1) as u32;
        let gy = u32::try_from(groups.div_ceil(gx as usize))?;
        ensure!(
            gy <= self.gpu.grid[1],
            "split-score dispatch exceeds device grid"
        );
        cmd.dispatch([gx, gy, 1])?;
        cmd.barrier();
        cmd.bind(&winner, &[p, h, o, s, w])?;
        cmd.dispatch([1, 1, 1])?;
        cmd.host_barrier();
        cmd.finish()?;
        self.gpu.submit(&[&cmd])?;
        let mut packet = [0u8; 64];
        w.read(0, &mut packet)?;
        Ok(Some(packet))
    }

    /// Stable left-then-right row partition for numeric and categorical cuts.
    pub(crate) fn partition(
        &mut self,
        column: BinSlice<'_>,
        rows: &mut [RowId],
        cut: u32,
        missing_left: bool,
        cat_words: &[u32],
    ) -> Result<Option<usize>> {
        let (col, bin_bytes) = match column {
            BinSlice::U8(col) => (cast_slice(col), 1u32),
            BinSlice::U16(col) => (cast_slice(col), 2u32),
        };
        ensure!(
            rows.len() <= U32_MAX && col.len() <= U32_MAX,
            "partition input exceeds u32 indexing"
        );
        ensure!(
            rows.iter()
                .all(|&r| (r as usize) < col.len() / bin_bytes as usize),
            "partition row outside column"
        );
        let result_bytes = 4usize
            .checked_add(
                rows.len()
                    .checked_mul(4)
                    .context("partition output overflow")?,
            )
            .context("partition output overflow")?;
        Self::reserve(&self.gpu, &mut self.tree_params, 24, false)?;
        Self::reserve(&self.gpu, &mut self.bins, col.len(), false)?;
        Self::reserve(&self.gpu, &mut self.tree_rows, rows.len() * 4, false)?;
        Self::reserve(
            &self.gpu,
            &mut self.tree_categories,
            std::mem::size_of_val(cat_words),
            false,
        )?;
        Self::reserve(&self.gpu, &mut self.tree_result, result_bytes, false)?;
        let p = Self::get(&self.tree_params)?;
        let c = Self::get(&self.bins)?;
        let r = Self::get(&self.tree_rows)?;
        let cats = Self::get(&self.tree_categories)?;
        let out = Self::get(&self.tree_result)?;
        let header = [
            rows.len() as u32,
            bin_bytes,
            cut,
            u32::from(missing_left),
            u32::try_from(cat_words.len())?,
            u32::try_from(col.len() / bin_bytes as usize)?,
        ];
        p.write(0, cast_slice(&header))?;
        c.write(0, col)?;
        cats.write(0, cast_slice(cat_words))?;
        if !rows.is_empty() {
            r.write(0, cast_slice(rows))?;
        }
        let mut cmd = self.gpu.command()?;
        cmd.host_barrier();
        cmd.bind(&self.partition, &[p, c, r, cats, out])?;
        cmd.dispatch([1, 1, 1])?;
        cmd.host_barrier();
        cmd.finish()?;
        self.gpu.submit(&[&cmd])?;
        let mut result = vec![0u32; rows.len() + 1];
        out.read(0, cast_slice_mut(&mut result))?;
        let left = result[0];
        ensure!(
            left as usize <= rows.len(),
            "invalid partition count from Vulkan shader"
        );
        rows.copy_from_slice(&result[1..]);
        Ok(Some(left as usize))
    }
}

#[cfg(test)]
mod tests;
