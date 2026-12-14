//! Assign terminal leaf values using the two generations of resident row IDs.
//! One recorded dispatch is shared by all levels. Only the span table changes.
use super::gpu::{Buffer, Command, Gpu};
use anyhow::{ensure, Context, Result};

const THREADS: usize = 256;
const GRID_BYTES: usize = 12;

pub(super) struct Updates {
    rows: Buffer,
    delta: Buffer,
    metadata: Buffer,
    command: Command,
    values: Vec<f32>,
    spans: Vec<[u32; 4]>,
}

impl Updates {
    pub(super) fn matches(&self, rows: &Buffer, n: usize) -> bool {
        self.rows.same(rows) && self.values.len() == n
    }
    pub(super) fn new(gpu: &Gpu, rows: &Buffer, n: usize, depth: usize) -> Result<Self> {
        let bytes = n.checked_mul(4).context("leaf delta size")?;
        let capacity = 1usize
            .checked_shl(depth as u32)
            .context("leaf span capacity")?;
        let delta = gpu.buffer(bytes, false, true)?;
        let metadata = gpu.buffer(capacity * 16 + GRID_BYTES, false, false)?;
        let program = gpu.program(include_bytes!("shaders/leaf.spv"), "main", 3)?;
        let mut command = gpu.command()?;
        command.barrier();
        command.bind(&program, &[rows, &delta, &metadata])?;
        command.indirect(&metadata, capacity * 16)?;
        command.host_barrier();
        command.finish()?;
        Ok(Self {
            rows: rows.clone(),
            delta,
            metadata,
            command,
            values: vec![0.; n],
            spans: Vec::with_capacity(capacity),
        })
    }
    pub(super) fn assign(
        &mut self,
        gpu: &Gpu,
        base: usize,
        leaves: &[(usize, usize, f32)],
    ) -> Result<()> {
        self.spans.clear();
        let mut longest = 0;
        for &(start, len, value) in leaves {
            if len == 0 {
                continue;
            }
            let offset = base.checked_add(start).context("leaf offset")?;
            ensure!(
                start
                    .checked_add(len)
                    .is_some_and(|end| end <= self.values.len())
                    && offset
                        .checked_add(len)
                        .is_some_and(|end| end <= self.rows.size / 4),
                "invalid leaf span"
            );
            self.spans.push([
                u32::try_from(offset)?,
                u32::try_from(len)?,
                value.to_bits(),
                0,
            ]);
            longest = longest.max(len);
        }
        if self.spans.is_empty() {
            return Ok(());
        }
        let grid = [
            u32::try_from(longest.div_ceil(THREADS))?,
            u32::try_from(self.spans.len())?,
            1,
        ];
        let offset = self.metadata.size - GRID_BYTES;
        ensure!(
            self.spans.len() <= offset / 16 && grid[0] <= gpu.grid[0] && grid[1] <= gpu.grid[1],
            "leaf dispatch too large"
        );
        self.metadata.write(0, bytemuck::cast_slice(&self.spans))?;
        self.metadata.write(offset, bytemuck::cast_slice(&grid))?;
        gpu.submit(&[&self.command])
    }
    pub(super) fn finish(&mut self, predictions: &mut [f32]) -> Result<()> {
        ensure!(
            predictions.len() == self.values.len(),
            "leaf output size mismatch"
        );
        self.delta
            .read(0, bytemuck::cast_slice_mut(&mut self.values))?;
        for (prediction, change) in predictions.iter_mut().zip(&self.values) {
            *prediction += change;
        }
        Ok(())
    }
}
