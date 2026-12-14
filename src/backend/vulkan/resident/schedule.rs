//! Partition independent work only after physical cache lookup. A stripe
//! owns a range of feature bins and score packets, never a second cache.
use super::*;
use std::time::Instant;

#[derive(Default)]
pub(super) struct Scheduler {
    trials: HashMap<(usize, usize, usize), Trials>,
    batches: [usize; 4],
    split: usize,
    hits: usize,
    selected: usize,
    disabled: bool,
}

#[derive(Default)]
struct Trials {
    samples: [Vec<u64>; 4],
    step: usize,
}
impl Trials {
    // Balanced forward/reverse passes on real levels only. Discard the first
    // sample of each path, when the driver can still be warming a pipeline.
    fn choose(&self, cap: usize) -> usize {
        let choices = cap.ilog2() as usize + 1;
        if self.step < choices * 6 {
            let j = self.step % choices;
            return 1
                << if self.step / choices % 2 == 0 {
                    j
                } else {
                    choices - 1 - j
                };
        }
        let mut best = u64::MAX;
        let mut lanes = 1;
        for (i, values) in self.samples[..choices].iter().enumerate() {
            let mut v: [u64; 5] = values[1..].try_into().unwrap();
            v.sort_unstable();
            let cost = v[v.len() / 2];
            if cost < best {
                best = cost;
                lanes = 1 << i;
            }
        }
        lanes
    }
}

pub(super) struct Stripe {
    parts: Vec<Command>,
    winner: Command,
}
#[derive(Default)]
pub(super) struct Kernels {
    clear: Option<Program>,
    hist: Option<Program>,
    score: HashMap<Variant, Program>,
}
impl Kernels {
    fn record(
        &mut self,
        gpu: &Gpu,
        bindings: &[&Buffer; BINDINGS],
        variant: Variant,
        winner: &Program,
        pieces: usize,
    ) -> Result<Stripe> {
        if self.clear.is_none() {
            self.clear = Some(gpu.program(RESIDENT, "stripe_clear", BINDINGS)?);
        }
        if self.hist.is_none() {
            self.hist = Some(Programs::reuse_program(gpu, "stripe_hist_r4")?);
        }
        if let std::collections::hash_map::Entry::Vacant(e) = self.score.entry(variant) {
            let name = match variant {
                Variant::Portable | Variant::Tiled256 => "stripe_score",
                Variant::Tiled128 => "stripe_score128",
                Variant::Dense128 => "stripe_dense128",
                Variant::Dense256 => "stripe_dense",
                _ => anyhow::bail!("unsupported Vulkan stripe scoring variant"),
            };
            let code: &[u8] = if variant == Variant::Portable {
                RESIDENT
            } else {
                include_bytes!("../shaders/tiled256.spv")
            };
            e.insert(gpu.program(code, name, BINDINGS)?);
        }
        let meta = bindings[3];
        let mut parts = Vec::with_capacity(pieces);
        for i in 0..pieces {
            let mut cmd = gpu.command()?;
            for (phase, program) in [
                self.clear.as_ref().unwrap(),
                self.hist.as_ref().unwrap(),
                &self.score[&variant],
            ]
            .into_iter()
            .enumerate()
            {
                cmd.barrier();
                cmd.bind_stripe(program, bindings, i as u32, pieces as u32)?;
                cmd.indirect(meta, meta.size - INDIRECT + 12 * phase)?;
            }
            cmd.finish()?;
            parts.push(cmd);
        }
        let mut cmd = gpu.command()?;
        cmd.barrier();
        cmd.bind(winner, bindings)?;
        cmd.indirect(meta, meta.size - 12)?;
        cmd.host_barrier();
        cmd.finish()?;
        Ok(Stripe { parts, winner: cmd })
    }
}

#[derive(Default)]
pub(super) struct Plan {
    split: Option<(usize, usize)>,
    lanes: usize,
    trial: Option<(usize, usize, usize)>,
}
fn queue_cap(
    available: usize,
    work: usize,
    spare: usize,
    unit: usize,
    columns: usize,
    misses: usize,
) -> usize {
    let capacity = available
        .min(work)
        .min(1usize.saturating_add(spare / unit.max(1)));
    let warm = columns.saturating_sub(misses);
    let active = capacity.min(1 + warm * capacity / columns.max(1)).max(1);
    1 << active.ilog2()
}

impl Scheduler {
    pub(super) fn report(&self) {
        eprintln!("vk_profile scheduling batches_1={} batches_2={} batches_4={} batches_8={} split={} hits={} selected={}",self.batches[0],self.batches[1],self.batches[2],self.batches[3],self.split,self.hits,self.selected);
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan(
        &mut self,
        gpu: &Gpu,
        programs: &mut Programs,
        blocks: &mut HashMap<usize, Block>,
        arena: &Arena,
        pairs: &Buffer,
        ids: &[usize],
        rows: usize,
    ) -> Result<Plan> {
        let base = Plan {
            lanes: 1,
            ..Plan::default()
        };
        let available = gpu.queue_count();
        if available <= 1 || ids.is_empty() {
            return Ok(base);
        }
        let mut wide = None;
        let mut fresh = 0;
        let mut columns = 0;
        let mut depth = 0;
        let mut nodes = 0;
        let mut active_bytes = 0;
        for &id in ids {
            let b = &blocks[&id];
            let ((_, hist, var), state, tune) = b.pending.context("missing queued block")?;
            // Default to measured queue counts only for independent,
            // resident wide batches. Explicit experiments can also stripe
            // individual reuse kernels, which need their own pipelines.
            if gpu.auto_blocks && (ids.len() < 2 || !matches!(hist, Histogram::WideBatch(_))) {
                return Ok(base);
            }
            let n = b.offsets.len() - 1;
            columns += n;
            fresh += b.misses;
            depth = state.depth;
            nodes = state.count;
            active_bytes += state.count * 16 * (*b.offsets.last().unwrap() as usize);
            if hist == Histogram::Reuse
                && n <= 512
                && n >= 2
                && tune.is_none()
                && !matches!(var, Variant::Sub256 | Variant::TwoBin | Variant::Short)
                && wide.is_none_or(|(_, width)| n > width)
                && !self.disabled
            {
                wide = Some((id, n));
            }
        }
        if depth == 0 {
            self.hits += columns - fresh;
            self.selected += columns;
        }
        let work = ids.len()
            + wide.map_or(0, |(_, n)| {
                if gpu.automatic {
                    (n / super::super::REUSE_COLUMNS).saturating_sub(1)
                } else {
                    n - 1
                }
            });
        let mut cap = 1usize << available.min(work).ilog2();
        if gpu.automatic {
            // Reserve headroom equivalent to each extra lane's share of
            // the working set. Actual data buffers remain shared.
            let unit = active_bytes.div_ceil(columns).max(1);
            cap = queue_cap(available, work, gpu.spare_bytes(), unit, columns, fresh);
        }
        if cap <= 1 {
            return Ok(base);
        }
        let mut plan = Plan {
            lanes: cap,
            ..Plan::default()
        };
        if gpu.automatic && fresh == 0 {
            // Separate sparse and busy levels using row tiles per node.
            let load = rows.div_ceil(TILE * nodes).max(1).ilog2() as usize;
            let key = (depth, load, cap);
            let trial = self.trials.entry(key).or_default();
            plan.lanes = trial.choose(cap);
            if trial.step < (cap.ilog2() as usize + 1) * 6 {
                plan.trial = Some(key);
            }
        } else if gpu.automatic {
            plan.lanes = 1 << plan.lanes.min(ids.len()).ilog2();
        }
        if plan.lanes > ids.len() {
            let (id, _) = wide.unwrap();
            let b = blocks.get_mut(&id).unwrap();
            let (key, _, _) = b.pending.unwrap();
            let pieces = plan.lanes - ids.len() + 1;
            if !b.stripes.contains_key(&(key, pieces)) {
                let bindings = b.bindings(pairs, arena, key.0);
                match programs
                    .stripes
                    .record(gpu, &bindings, key.2, &programs.winner, pieces)
                {
                    Ok(s) => {
                        b.stripes.insert((key, pieces), s);
                    }
                    Err(e) => {
                        eprintln!("warning: Vulkan column splitting unavailable: {e}");
                        self.disabled = true;
                        return Ok(base);
                    }
                }
            }
            plan.split = Some((id, pieces));
        }
        Ok(plan)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit<'a>(
        &mut self,
        gpu: &Gpu,
        blocks: &'a HashMap<usize, Block>,
        ids: &[usize],
        plan: Plan,
        mut commands: Vec<&'a Command>,
        chain: bool,
    ) -> Result<()> {
        let grouped = chain && plan.split.is_none();
        if chain && !grouped {
            for &id in ids {
                commands.push(blocks[&id].preparation());
            }
        }
        let prefix = commands.len();
        let mut suffix = None;
        for &id in ids {
            let b = &blocks[&id];
            let (key, _, _) = b.pending.context("missing Vulkan scheduled level")?;
            if let Some((_, pieces)) = plan.split.filter(|&(s, _)| s == id) {
                let stripe = &b.stripes[&(key, pieces)];
                commands.extend(&stripe.parts);
                suffix = Some(&stripe.winner);
            } else {
                if grouped {
                    commands.push(b.preparation());
                }
                commands.push(&b.commands[&key]);
            }
        }
        commands.extend(suffix);
        let start = plan.trial.map(|_| Instant::now());
        super::super::gpu::submit_independent(
            gpu,
            &commands,
            prefix,
            if grouped { 2 } else { 1 },
            usize::from(suffix.is_some()),
            plan.lanes,
        )?;
        if let Some((key, started)) = plan.trial.zip(start) {
            let trial = self.trials.get_mut(&key).unwrap();
            trial.samples[plan.lanes.ilog2() as usize].push(started.elapsed().as_nanos() as u64);
            trial.step += 1;
        }
        if !ids.is_empty() {
            self.batches[plan.lanes.ilog2() as usize] += 1;
            self.split += usize::from(plan.split.is_some());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_by_work_memory_hit_rate_and_device() {
        assert_eq!(queue_cap(8, 9, 0, 10, 10, 0), 1);
        assert_eq!(queue_cap(8, 9, 30, 10, 10, 0), 4);
        assert_eq!(queue_cap(8, 9, 100, 10, 10, 10), 1);
        assert_eq!(queue_cap(8, 9, 100, 10, 10, 5), 4);
        assert_eq!(queue_cap(2, 9, 100, 10, 10, 0), 2);
        assert_eq!(queue_cap(8, 3, 100, 10, 10, 0), 2);
        assert_eq!(queue_cap(8, 9, 100, 10, 10, 0), 8);
    }
    #[test]
    fn balanced_trials_ignore_cold_samples_and_resolve_ties() {
        for cap in [1usize, 2, 4, 8] {
            let mut t = Trials::default();
            for _ in 0..6 * (cap.ilog2() + 1) {
                let n = t.choose(cap);
                let lane = &mut t.samples[n.ilog2() as usize];
                lane.push(if lane.is_empty() {
                    1000
                } else if n >= 4 {
                    10
                } else {
                    20
                });
                t.step += 1;
            }
            assert_eq!(t.choose(cap), if cap >= 4 { 4 } else { 1 });
        }
    }
}
