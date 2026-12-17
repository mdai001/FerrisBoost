// Each sign occupies 29 complete binary32 binades, ordered by magnitude.
use super::gpu::{Buffer, Gpu};
use anyhow::{ensure, Result};
use rayon::prelude::*;

const FIRST: u32 = (127 - 25) << 23;
const END: u32 = (127 + 4) << 23;
const SIGN: u32 = 1 << 31;
const WIDTH: u32 = 2048;
const PER_SIGN: u32 = (END - FIRST) / WIDTH;
const BLOCKS: u32 = 2 * PER_SIGN;

// Building the host-specific table evaluates exp once per covered
// binary32 input. Avoid this setup on short fits unless requested.
pub(super) const TABLE_INPUTS: usize = BLOCKS as usize * WIDTH as usize;
const Q: i64 = 1 << 36;

#[repr(C)]
struct Block {
    c: [i64; 3],
    base_count: u32, // high exponent field plus 12-bit exception count
    start: u32,
}

#[repr(C)]
struct Correction {
    index: u32,
    bits: u32,
}

#[derive(Default)]
pub(super) struct Table {
    blocks: Vec<Block>,
    corrections: Vec<Correction>,
}

fn first_bits(id: u32) -> u32 {
    (if id >= PER_SIGN { SIGN } else { 0 }) | (FIRST + (id % PER_SIGN) * WIDTH)
}

impl Block {
    fn new(first: u32, start: u32) -> Self {
        let center = first + WIDTH / 2;
        let x = f64::from(f32::from_bits(center));
        let dx = f64::from(f32::from_bits(center + 1)) - x; // signed
        let y = x.exp();
        let e = (y.to_bits() >> 52) as i32 - 1023;
        let ulp = f64::from_bits(((e - 23 + 1023) as u64) << 52);
        let s = (y / ulp) * Q as f64;
        let c = [s, s * dx, s * dx * dx * 0.5].map(|v| v.round() as i64);
        // The polynomial includes the implicit leading one of the significand.
        Self {
            c,
            base_count: ((e + 126) as u32) << 23,
            start,
        }
    }

    fn predict(&self, i: u32) -> u32 {
        let t = i64::from(i) - 1024;
        let [a, b, c] = self.c;
        // s < 2^60, |dx*t| <= 2^-10. Round positive Q36 half up.
        let q = a + t * (b + t * c);
        (self.base_count & 0x7f80_0000) + ((q + Q / 2) >> 36) as u32
    }
}

fn extend(table: &mut Table, range: std::ops::Range<u32>) {
    for id in range {
        let first = first_bits(id);
        let mut b = Block::new(first, table.corrections.len() as u32);
        for index in 0..WIDTH {
            let bits = f32::from_bits(first + index).exp().to_bits();
            if bits != b.predict(index) {
                table.corrections.push(Correction { index, bits });
            }
        }
        b.base_count |= table.corrections.len() as u32 - b.start;
        table.blocks.push(b);
    }
}

impl Table {
    // Use only the otherwise waiting caller. A short polling interval bounds
    // the extra work if the reader finishes early. Never expose a partial
    // table to a shader or reuse it across fits.
    pub(super) fn while_reading(waiting: &dyn Fn() -> bool) -> Self {
        let mut table = Self::default();
        let mut start = 0;
        while start < BLOCKS && waiting() {
            let end = (start + 64).min(BLOCKS);
            extend(&mut table, start..end);
            start = end;
        }
        table
    }

    fn complete(mut self, end: u32) -> Self {
        let start = self.blocks.len() as u32;
        if start == end {
            return self;
        }
        // More than one chunk per worker allows pipeline compilation and
        // uneven correction counts without pinning a long tail to one worker.
        let count = (rayon::current_num_threads() * 8).min((end - start) as usize) as u32;
        let parts: Vec<_> = (0..count)
            .into_par_iter()
            .map(|i| {
                let edge =
                    |n| start + (u64::from(n) * u64::from(end - start) / u64::from(count)) as u32;
                let mut part = Table::default();
                part.blocks.reserve_exact((edge(i + 1) - edge(i)) as usize);
                extend(&mut part, edge(i)..edge(i + 1));
                part
            })
            .collect();
        self.blocks.reserve_exact((end - start) as usize);
        self.corrections
            .reserve_exact(parts.iter().map(|p| p.corrections.len()).sum());
        for mut part in parts {
            let offset = self.corrections.len() as u32;
            for b in &mut part.blocks {
                b.start += offset;
            }
            self.blocks.append(&mut part.blocks);
            self.corrections.append(&mut part.corrections);
        }
        self
    }

    // The first lookup buffer has three signed 64-bit coefficients, low word first, then
    // packed exponent/count and first correction. The second has sorted fixes.
    fn storage(&self) -> (Vec<[u32; 8]>, Vec<[u32; 2]>) {
        let blocks = self
            .blocks
            .iter()
            .map(|b| {
                let [a, l, q] = b.c;
                [
                    a as u32,
                    (a >> 32) as u32,
                    l as u32,
                    (l >> 32) as u32,
                    q as u32,
                    (q >> 32) as u32,
                    b.base_count,
                    b.start,
                ]
            })
            .collect();
        let fixes = self.corrections.iter().map(|f| [f.index, f.bits]).collect();
        (blocks, fixes)
    }
}

#[cfg(test)]
#[test]
fn partially_prepared_table_preserves_shader_layout() {
    use std::cell::Cell;
    let calls = Cell::new(0);
    let partial = Table::while_reading(&|| {
        calls.set(calls.get() + 1);
        calls.get() == 1
    });
    assert_eq!(partial.blocks.len(), 64);
    let mut reference = Table::default();
    extend(&mut reference, 0..193);
    let expected = reference.storage();
    for table in [Table::default(), partial, reference] {
        assert_eq!(table.complete(193).storage(), expected);
    }
}

// A table belongs to the host math implementation of this process.
// Keep only coefficients and corrections on the device, never ship a
// pre-generated table tied to the build machine's libm.
pub(super) struct Margins {
    pub values: Buffer,
    pub blocks: Buffer,
    pub fixes: Buffer,
    pub updates: usize,
    pub samples: usize,
}

// Return the number of prediction bytes initialized by a device fill.
// Compare raw words so -0.0, +0.0 and distinct NaN payloads stay distinct.
fn init_values(gpu: &Gpu, values: &Buffer, pred: &[f32], labels: &[f32]) -> Result<usize> {
    let half = std::mem::size_of_val(pred);
    ensure!(
        pred.len() == labels.len() && half <= values.size / 2,
        "invalid Vulkan margin buffer"
    );
    if !values.mapped() && !pred.is_empty() {
        let word = pred[0].to_bits();
        if pred.iter().all(|v| v.to_bits() == word) {
            let staging = gpu.buffer(half, false, false)?;
            staging.write(0, bytemuck::cast_slice(labels))?;
            let mut cmd = gpu.command()?;
            cmd.host_barrier();
            cmd.fill_prefix(values, half, word)?;
            cmd.copy(&staging, values, 0, half, half)?;
            cmd.barrier();
            cmd.finish()?;
            gpu.submit(&[&cmd])?;
            return Ok(half);
        }
    }
    values.write(0, bytemuck::cast_slice(pred))?;
    values.write(half, bytemuck::cast_slice(labels))?;
    Ok(0)
}

#[cfg(test)]
#[test]
#[ignore = "requires a Vulkan compute adapter"]
fn initial_margin_fill_preserves_words_and_labels() -> Result<()> {
    let gpu = Gpu::new(0, None)?;
    let labels = [1.0_f32, 0.0, 1.0, 1.0, 0.0];
    let half = std::mem::size_of_val(&labels);
    for device_only in [true, false] {
        let values = gpu.buffer(2 * half, device_only, false)?;
        assert_eq!(values.mapped(), !device_only);
        for (pred, uniform) in [
            ([0.0_f32; 5], true),
            ([-0.0; 5], true),
            ([-1.375; 5], true),
            ([f32::from_bits(0x7fc0_0123); 5], true),
            ([0.0, 0.0, 0.0, 0.0, -0.0], false),
            ([1.0, 2.0, 3.0, 4.0, 5.0], false),
        ] {
            let filled = init_values(&gpu, &values, &pred, &labels)?;
            assert_eq!(filled, if device_only && uniform { half } else { 0 });
            let mut words = [0_u32; 10];
            values.read(0, bytemuck::cast_slice_mut(&mut words))?;
            assert_eq!(words[..5], pred.map(f32::to_bits));
            assert_eq!(words[5..], labels.map(f32::to_bits));
        }
    }
    Ok(())
}

impl Margins {
    pub fn new(
        gpu: &Gpu,
        pred: &[f32],
        labels: &[f32],
        spare: usize,
        prefix: Table,
    ) -> Result<Option<Self>> {
        ensure!(pred.len() == labels.len(), "invalid training margins");
        let block_bytes = BLOCKS as usize * 32;
        let rows = pred.len();
        // The row buffer replaces the 8 B per row quantizer input. Account
        // for one staging transfer and alignment in the remaining budget.
        let space = spare.min(gpu.spare_bytes());
        if block_bytes > gpu.max_range || space < block_bytes + block_bytes.max(rows * 8) + 3 * 4096
        {
            return Ok(None);
        }
        let profile = super::enabled("FB_VULKAN_PROFILE", false);
        let started = std::time::Instant::now();
        let prepared = prefix.blocks.len();
        let table = prefix.complete(BLOCKS);
        let built = started.elapsed();
        let (blocks, mut fixes) = table.storage();
        let packed = started.elapsed();
        if fixes.is_empty() {
            fixes.push([0; 2]);
        }
        let fix_bytes = fixes.len() * 8;
        if fix_bytes > gpu.max_range
            || space < block_bytes + fix_bytes + block_bytes.max(fix_bytes).max(rows * 8) + 3 * 4096
        {
            return Ok(None);
        }
        let upload = |bytes: &[u8]| -> Result<Buffer> {
            let b = gpu.buffer(bytes.len(), true, false)?;
            b.write(0, bytes)?;
            Ok(b)
        };
        let blocks = upload(bytemuck::cast_slice(&blocks))?;
        let fixes = upload(bytemuck::cast_slice(&fixes))?;
        let values = gpu.buffer(rows * 8, true, false)?;
        let fill_bytes = init_values(gpu, &values, pred, labels)?;
        if profile {
            eprintln!(
                "vk_profile exact_table prepared_blocks={prepared} blocks={BLOCKS} corrections={} remaining_ms={:.3} pack_ms={:.3} upload_ms={:.3}",
                table.corrections.len(), built.as_secs_f64() * 1e3, (packed - built).as_secs_f64() * 1e3,
                (started.elapsed() - packed).as_secs_f64() * 1e3
            );
            let mapped_bytes = if values.mapped() { values.size } else { 0 };
            let upload_bytes = values.size - mapped_bytes - fill_bytes;
            eprintln!(
                "vk_profile margin_init upload_bytes={upload_bytes} fill_bytes={fill_bytes} mapped_bytes={mapped_bytes}"
            );
        }
        Ok(Some(Self {
            blocks,
            fixes,
            values,
            samples: 0,
            updates: 0,
        }))
    }
}
