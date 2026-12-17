//! Score masked, constrained and symmetric splits on resident histograms.
use super::*;
use crate::hist::SplitRules;

const CODE: &[u8] = include_bytes!("../shaders/special.spv");

pub(super) struct Special {
    wide: Option<Program>,
    subtract: Program,
    evaluate: Program,
    finish: Program,
    rules: Buffer,
}

impl Special {
    pub(super) fn new(gpu: &Gpu, bytes: usize, width: usize) -> Result<Self> {
        let code: &[u8] = if width <= 64 {
            include_bytes!("../shaders/special_short.spv")
        } else {
            CODE
        };
        let program = |entry| gpu.program(code, entry, 6);
        Ok(Self {
            wide: (width > 256).then(|| program("wide_prefix")).transpose()?,
            subtract: program("subtract")?,
            evaluate: program("evaluate")?,
            finish: program("finish")?,
            rules: gpu.buffer(bytes, false, false)?,
        })
    }

    pub(super) fn run(
        &self,
        gpu: &Gpu,
        cmd: &mut Command,
        buffers: &[&Buffer; BINDINGS],
        level: &Level<'_>,
        spec: &SplitRules<'_>,
    ) -> Result<Vec<[u8; 64]>> {
        let count = level.nodes.len();
        let features = level.offsets.len() - 1;
        ensure!(
            features > 0
                && features <= gpu.grid[0] as usize
                && spec.ids.len() == features
                && spec.bounds.len() == count,
            "invalid Vulkan split dimensions"
        );
        let p = spec.params;
        let mut words = vec![
            p.alpha.to_bits(),
            p.max_delta_step.to_bits(),
            p.max_cat_threshold,
            spec.symmetric as u32,
        ];
        for (j, &id) in spec.ids.iter().enumerate() {
            let width = level.offsets[j + 1] - level.offsets[j];
            let kind = if !spec.categories.get(id as usize).copied().unwrap_or(false) {
                0
            } else if width < p.max_cat_to_onehot {
                1
            } else {
                2
            };
            ensure!(kind == 0 || width <= 256, "Vulkan category mask overflow");
            words.push(kind | ((p.monotone_of(id) as u32) << 2));
        }
        for b in spec.bounds {
            words.extend([b.lower.to_bits(), b.upper.to_bits()]);
        }
        for node in 0..count {
            for chunk in spec.ids.chunks(32) {
                words.push(chunk.iter().enumerate().fold(0u32, |bits, (j, &f)| {
                    bits | (((spec.allowed)(node, f) as u32) << j)
                }));
            }
        }
        self.rules.write(0, cast_slice(&words))?;
        let args = [
            buffers[3],
            buffers[1],
            buffers[4],
            buffers[5],
            buffers[6],
            &self.rules,
        ];
        if level.offsets.windows(2).any(|w| w[1] - w[0] > 256) {
            cmd.barrier();
            cmd.bind(
                self.wide
                    .as_ref()
                    .context("missing Vulkan numeric prefix pass")?,
                &args,
            )?;
            cmd.dispatch([features as u32, count as u32, 1])?;
        }
        if level.depth != 0 {
            cmd.barrier();
            cmd.bind(&self.subtract, &args)?;
            cmd.indirect(buffers[3], buffers[3].size - INDIRECT)?;
        }
        cmd.barrier();
        cmd.bind(&self.evaluate, &args)?;
        cmd.dispatch([
            features.min(512) as u32,
            if spec.symmetric { 1 } else { count as u32 },
            1,
        ])?;
        cmd.barrier();
        cmd.bind(&self.finish, &args)?;
        cmd.dispatch([count as u32, 1, 1])?;
        cmd.host_barrier();
        cmd.finish()?;
        gpu.submit(&[cmd])?;
        let mut out = vec![[0u8; 64]; count];
        buffers[6].read(0, out.as_flattened_mut())?;
        if super::super::enabled("FB_VULKAN_PROFILE", false) {
            eprintln!("vk_profile special_score nodes={count} features={features} symmetric={} depth={} readback_bytes={}",spec.symmetric,level.depth,64*count);
        }
        Ok(out)
    }
}

pub(crate) fn decode(
    packets: Vec<[u8; 64]>,
    totals: &[GradPairFixed],
    spec: &SplitRules<'_>,
    offsets: &[u32],
) -> Result<Vec<Option<crate::split::SplitCandidate>>> {
    ensure!(
        packets.len() == totals.len(),
        "incomplete Vulkan split readback"
    );
    packets
        .into_iter()
        .zip(totals)
        .map(|(packet, &total)| {
            let words: [u32; 16] = bytemuck::cast(packet);
            if words[2] == u32::MAX {
                return Ok(None);
            }
            let index = words[2] as usize;
            let &feat = spec
                .ids
                .get(index)
                .context("Vulkan split feature outside block")?;
            let width = offsets[index + 1] - offsets[index];
            let bin = words[3] & 0x7fff_ffff;
            let gain = f64::from_bits(bytemuck::cast([words[0], words[1]])) as f32;
            ensure!(
                bin <= width
                    && (!spec.categories.get(feat as usize).copied().unwrap_or(false) || bin == 0)
                    && if spec.symmetric {
                        gain.is_finite()
                    } else {
                        gain > 1e-6
                    },
                "invalid Vulkan split packet"
            );
            let left = GradPairFixed {
                grad: bytemuck::cast([words[4], words[5]]),
                hess: bytemuck::cast([words[6], words[7]]),
            };
            let cats = spec
                .categories
                .get(feat as usize)
                .copied()
                .unwrap_or(false)
                .then(|| {
                    crate::categorical::CatBits::Small(bytemuck::cast::<[u32; 8], [u64; 4]>(
                        words[8..].try_into().unwrap(),
                    ))
                });
            Ok(Some(crate::split::SplitCandidate {
                feat,
                bin,
                gain,
                missing_left: words[3] >> 31 != 0,
                left,
                right: total - left,
                cats,
            }))
        })
        .collect()
}
