//! Calibrate once per device and feature class, on an actual resident level.
//! The first production pass uses the portable scorer. Reuse its immutable
//! scanned bins and parents for the trials, including on a deferred batch.

use super::{Buffer, Command, Gpu, Program, Stats, BINDINGS, RESIDENT};
use anyhow::{ensure, Result};
use std::collections::HashMap;
use std::time::Instant;

const SUBGROUP: &[u8] = include_bytes!("../shaders/subgroup.spv");
pub(super) const TILED: &[u8] = include_bytes!("../shaders/tiled256.spv");

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Variant {
    Portable,
    Short,
    TwoBin,
    Sub256,
    Tiled256,
    Tiled128,
    Dense256,
    Dense128,
    Paired128,
}

impl Variant {
    fn load(self, gpu: &Gpu) -> Result<Program> {
        let (code, entry): (&[u8], &str) = match self {
            Self::Short => (TILED, "short_score"),
            Self::Portable => (RESIDENT, "level_score"),
            Self::TwoBin => (SUBGROUP, "level_score128"),
            Self::Sub256 => (SUBGROUP, "level_score"),
            Self::Tiled256 => (TILED, "level_score"),
            Self::Tiled128 => (TILED, "level_score128"),
            Self::Dense256 => (TILED, "dense_score"),
            Self::Dense128 => (TILED, "dense_score128"),
            Self::Paired128 => (
                include_bytes!("../shaders/paired128.spv"),
                "paired_score128",
            ),
        };
        gpu.program(code, entry, BINDINGS)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Bucket {
    Short,
    TwoBin,
    Wide {
        bits: u32,
        multiple: bool,
        dense: bool,
        large: bool,
    },
}

impl Bucket {
    pub(super) fn root(offsets: &[u32]) -> Option<Self> {
        let widest = offsets.windows(2).map(|w| w[1] - w[0]).max()?;
        let multiple = offsets.len() > 513;
        // Try one lane per feature when the whole block fits a single
        // 64-bin tile. Calibration compares it with the portable scorer.
        if offsets.len() <= 65 && *offsets.last()? <= 64 {
            return Some(Self::Short);
        }
        match widest {
            129..=256 if !multiple => Some(Self::TwoBin),
            257.. => Some(Self::Wide {
                bits: u32::BITS - (widest - 1).leading_zeros(),
                multiple,
                dense: false,
                large: false,
            }),
            _ => None,
        }
    }

    pub(super) fn frontier(mut self, nodes: usize) -> Option<Self> {
        if let Self::Wide { large, .. } = &mut self {
            *large = nodes >= 32;
        }
        (nodes >= 8).then_some(self)
    }

    fn options(self, threads: usize) -> &'static [Variant] {
        use Variant::*;
        match self {
            _ if threads < 128 => &[],
            Self::Short => &[Short],
            Self::TwoBin => &[TwoBin],
            Self::Wide { dense: true, .. } if threads >= 256 => &[Sub256, Dense256, Dense128],
            Self::Wide { dense: true, .. } => &[Dense128],
            Self::Wide { .. } if threads >= 256 => &[Sub256, Tiled256, Tiled128],
            Self::Wide { .. } => &[Tiled128],
        }
    }
}

pub(super) struct Scoring {
    threads: usize,
    routes: HashMap<Bucket, Variant>,
    programs: HashMap<Variant, Option<Program>>,
}

impl Scoring {
    pub(super) fn new(gpu: &Gpu) -> Self {
        Self {
            threads: gpu.score_threads,
            routes: HashMap::new(),
            programs: HashMap::new(),
        }
    }

    pub(super) fn cold(&self) -> bool {
        self.programs.is_empty()
    }

    // A block can switch back to portable when column sampling first
    // encounters a missing value. Never reuse a dense route in that case.
    pub(super) fn resident_variant(&mut self, gpu: &Gpu, dense_bytes: bool) -> Result<Variant> {
        if dense_bytes && self.threads >= 128 && self.paired(gpu) {
            return Ok(Variant::Paired128);
        }
        if let std::collections::hash_map::Entry::Vacant(slot) =
            self.programs.entry(Variant::Portable)
        {
            slot.insert(Some(Variant::Portable.load(gpu)?));
        }
        Ok(Variant::Portable)
    }

    fn paired(&mut self, gpu: &Gpu) -> bool {
        self.programs
            .entry(Variant::Paired128)
            .or_insert_with(|| Variant::Paired128.load(gpu).ok())
            .is_some()
    }

    pub(super) fn stream_variant(&mut self, gpu: &Gpu, dense: bool) -> Result<Variant> {
        if self.threads < 128 {
            return self.resident_variant(gpu, false);
        }
        if dense && self.paired(gpu) {
            return Ok(Variant::Paired128);
        }
        let kind = if dense {
            Variant::Dense128
        } else {
            Variant::Tiled128
        };
        if self
            .programs
            .entry(kind)
            .or_insert_with(|| kind.load(gpu).ok())
            .is_some()
        {
            Ok(kind)
        } else {
            self.resident_variant(gpu, false)
        }
    }

    pub(super) fn select(
        &self,
        base: Variant,
        bucket: Option<Bucket>,
    ) -> (Variant, Option<Bucket>) {
        if base != Variant::Portable {
            return (base, None);
        }
        match bucket.and_then(|b| self.routes.get(&b)) {
            Some(&variant) => (variant, None),
            None => (Variant::Portable, bucket),
        }
    }

    pub(super) fn program(&self, variant: Variant) -> &Program {
        self.programs[&variant]
            .as_ref()
            .expect("selected score pipeline")
    }

    pub(super) fn calibrate(
        &mut self,
        gpu: &Gpu,
        bucket: Bucket,
        bindings: &[&Buffer; BINDINGS],
        winner: &Program,
        reference: &[u8],
        stats: &mut Stats,
    ) -> Result<()> {
        if self.routes.contains_key(&bucket) {
            return Ok(());
        }
        // Compile only missing candidates on the existing pool. Each job
        // creates its own pipeline and never touches the worker or queue.
        // Cache failed optional creations too, across calibration buckets.
        use rayon::prelude::*;
        self.routes.insert(bucket, Variant::Portable);
        let options = bucket.options(self.threads);
        let missing: Vec<_> = options
            .iter()
            .copied()
            .filter(|v| !self.programs.contains_key(v))
            .collect();
        let compiled: Vec<_> = missing
            .into_par_iter()
            .map(|v| (v, v.load(gpu).ok()))
            .collect();
        self.programs.extend(compiled);

        // Keep recording, exact checks, and tie order deterministic.
        let mut trials = Vec::with_capacity(1 + options.len());
        for &variant in options {
            if let Some(program) = &self.programs[&variant] {
                if let Ok(trial) = Trial::record(gpu, bindings, winner, program, variant) {
                    trials.push(trial);
                }
            }
        }
        if trials.is_empty() {
            return Ok(());
        }
        let Ok(portable) = Trial::record(
            gpu,
            bindings,
            winner,
            self.program(Variant::Portable),
            Variant::Portable,
        ) else {
            return Ok(());
        };
        trials.insert(0, portable);

        let mut actual = vec![0u8; reference.len()];
        // One warmup then two forward/reverse pairs. Portable runs last,
        // restoring all derived bins before any child can consume them.
        for pass in 0..5 {
            for i in 0..trials.len() {
                let index = if pass == 2 || pass == 4 {
                    trials.len() - 1 - i
                } else {
                    i
                };
                let trial = &mut trials[index];
                if !trial.exact {
                    continue;
                }
                let start = Instant::now();
                gpu.submit(&[&trial.command])?;
                let ns = start.elapsed().as_nanos() as f64;
                stats.score_submits += 1;
                if pass > 0 {
                    trial.samples[pass - 1] = ns;
                }
                bindings[6].read(0, &mut actual)?;
                trial.exact = actual == reference;
                ensure!(
                    trial.exact || trial.variant != Variant::Portable,
                    "Vulkan portable score changed during calibration"
                );
            }
        }
        let mut chosen = Variant::Portable;
        let mut limit = trials[0].bounds().0;
        for trial in &trials[1..] {
            if trial.exact {
                let upper = trial.bounds().1;
                if upper < limit {
                    chosen = trial.variant;
                    limit = upper;
                }
            }
        }
        self.routes.insert(bucket, chosen);
        if super::super::enabled("FB_VULKAN_PROFILE", false) {
            eprintln!(
                "vk_profile device={} score_bucket={bucket:?} score={chosen:?}",
                gpu.info.index
            );
        }
        Ok(())
    }
}

struct Trial {
    command: Command,
    variant: Variant,
    samples: [f64; 4],
    exact: bool,
}

impl Trial {
    fn record(
        gpu: &Gpu,
        bindings: &[&Buffer; BINDINGS],
        winner: &Program,
        score: &Program,
        variant: Variant,
    ) -> Result<Self> {
        let meta = bindings[3];
        let mut command = gpu.command()?;
        let phases: &[(&Program, usize)] = if variant == Variant::Short {
            &[(score, 12)]
        } else {
            &[(score, 24), (winner, 12)]
        };
        for &(program, back) in phases {
            command.barrier();
            command.bind(program, bindings)?;
            command.indirect(meta, meta.size - back)?;
        }
        command.host_barrier();
        command.finish()?;
        Ok(Self {
            command,
            variant,
            samples: [0.0; 4],
            exact: true,
        })
    }

    fn bounds(&self) -> (f64, f64) {
        fn median(mut values: [f64; 4]) -> f64 {
            values.sort_unstable_by(f64::total_cmp);
            (values[1] + values[2]) / 2.0
        }
        let center = median(self.samples);
        let mad = median(self.samples.map(|v| (v - center).abs()));
        (center - mad, center + mad)
    }
}
