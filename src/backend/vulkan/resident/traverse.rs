//! Apply a completed tree to every row, including rows omitted by subsampling.
use super::{Buffer, Command, Engine};
use crate::backend::vulkan::quantize::dispatch_grid;
use anyhow::Result;
use bytemuck::cast_slice;

pub(super) struct Traversal {
    command: Command,
    bindings: [Buffer; 4],
    rows: usize,
}

impl Engine {
    pub(crate) fn clear_traversal(&mut self) {
        self.traversal = None;
        self.traversal_program = None;
    }
    pub(crate) fn apply_rules(
        &mut self,
        tree: &mut [[u32; 6]],
        masks: &[u32],
        pred: &mut [f32],
    ) -> Result<bool> {
        // Scoring and partition have retired. This mapped pair generation
        // will be overwritten by begin() before the next tree reads it.
        if self.external || self.rules.is_none() {
            return Ok(false);
        }
        let Some(output) = self.pairs.clone() else {
            return Ok(false);
        };
        self.traverse(tree, pred, &output, false, masks)
    }

    pub(crate) fn traverse(
        &mut self,
        tree: &mut [[u32; 6]],
        pred: &mut [f32],
        output: &Buffer,
        resident: bool,
        masks: &[u32],
    ) -> Result<bool> {
        let groups = pred.len().div_ceil(128);
        let Some(dispatch) = dispatch_grid(self.gpu.grid, groups) else {
            return Ok(false);
        };
        if (!self.external && self.rules.is_none())
            || pred.is_empty()
            || u32::try_from(pred.len()).is_err()
            || pred.len() > output.size / 4
            || self.arena.as_ref().is_none_or(|a| a.nrows != pred.len())
            || tree.is_empty()
            || tree.len() > (u32::MAX as usize - 4) / 6
        {
            return Ok(false);
        }
        let mut ids: Vec<_> = self
            .blocks
            .iter()
            .filter(|(_, b)| b.completed.is_some())
            .map(|(&id, _)| id)
            .collect();
        if ids.len() > 2 || ids.is_empty() {
            return Ok(false);
        }
        ids.sort_unstable();
        // Only mutate scratch metadata. On fallback the caller still has the original tree.
        let count = tree.len();
        for (i, node) in tree.iter_mut().enumerate() {
            if node[0] == u32::MAX {
                continue;
            }
            if node[4..]
                .iter()
                .any(|&c| c as usize <= i || c as usize >= count)
            {
                return Ok(false);
            }
            let Some(k) = ids.iter().position(|&id| id == node[0] as usize) else {
                return Ok(false);
            };
            let block = &self.blocks[&ids[k]];
            // A mapped cache has the same physical column slots. Odd strides
            // cannot use DMA, but a present slot is still safe to read.
            if (node[3] & 2 != 0 && (node[2] as usize + 8 > masks.len() || resident))
                || !block
                    .present
                    .get(node[1] as usize)
                    .copied()
                    .unwrap_or(false)
                || (node[1] as u64 + 1) * pred.len() as u64 > u32::MAX as u64
            {
                return Ok(false);
            }
            node[0] = k as u32;
        }
        // The final partition has finished. Reuse its metadata and the quantizer's
        // upload buffer until the next tree. No additional device allocation.
        let a = &self.blocks[&ids[0]];
        let b = &self.blocks[ids.last().unwrap()];
        if a.meta
            .size
            .saturating_sub(16 + std::mem::size_of_val(masks))
            / 24
            < count
        {
            return Ok(false);
        }
        a.meta.write(
            0,
            cast_slice(&[
                pred.len() as u32,
                a.width as u32,
                b.width as u32,
                count as u32,
            ]),
        )?;
        a.meta.write(16, cast_slice(tree.as_flattened()))?;
        if !masks.is_empty() {
            a.meta.write(16 + 24 * count, cast_slice(masks))?;
        }
        let bindings = [&a.bins, &b.bins, &a.meta, output];
        if self.traversal.as_ref().is_none_or(|old| {
            old.rows != pred.len() || old.bindings.iter().zip(bindings).any(|(x, y)| !x.same(y))
        }) {
            if self.traversal_program.is_none() {
                let Ok(program) = self.gpu.program(
                    if resident {
                        include_bytes!("../shaders/traverse_resident.spv")
                    } else if self.rules.is_some() {
                        include_bytes!("../shaders/traverse.spv")
                    } else {
                        include_bytes!("../shaders/traverse_numeric.spv")
                    },
                    "traverse",
                    4,
                ) else {
                    return Ok(false);
                };
                self.traversal_program = Some(program);
            }
            let record = || -> Result<Command> {
                let mut cmd = self.gpu.command()?;
                cmd.barrier();
                cmd.bind(self.traversal_program.as_ref().unwrap(), &bindings)?;
                cmd.dispatch(dispatch)?;
                // The next sampler consumes this on the device. Also make a
                // coherent mapping visible on the exceptional recovery path.
                cmd.host_barrier();
                cmd.finish()?;
                Ok(cmd)
            };
            let Ok(command) = record() else {
                return Ok(false);
            };
            self.traversal = Some(Traversal {
                command,
                bindings: bindings.map(Clone::clone),
                rows: pred.len(),
            });
        }
        let cached = self.traversal.as_ref().unwrap();
        self.gpu.submit(&[&cached.command])?;
        if !resident {
            output.add_traversal_delta(pred)?;
        }
        self.stats.traversals += 1;
        Ok(true)
    }
}
