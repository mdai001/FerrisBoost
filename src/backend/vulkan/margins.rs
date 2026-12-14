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
struct Table {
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

fn build(range: std::ops::Range<u32>) -> Table {
    let mut table = Table::default();
    table.blocks.reserve_exact(range.len());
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
    table
}

impl Table {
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

    fn assemble(parts: Vec<Self>) -> Self {
        let mut result = Self {
            blocks: Vec::with_capacity(BLOCKS as usize),
            corrections: Vec::with_capacity(parts.iter().map(|p| p.corrections.len()).sum()),
        };
        for mut part in parts {
            let offset = result.corrections.len() as u32;
            for b in &mut part.blocks {
                b.start += offset;
            }
            result.blocks.append(&mut part.blocks);
            result.corrections.append(&mut part.corrections);
        }
        result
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

impl Margins {
    pub fn new(gpu: &Gpu, pred: &[f32], labels: &[f32], spare: usize) -> Result<Option<Self>> {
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
        let parts = rayon::current_num_threads().min(BLOCKS as usize) as u32;
        let items = (0..parts)
            .into_par_iter()
            .map(|i| {
                let edge = |n| (u64::from(n) * u64::from(BLOCKS) / u64::from(parts)) as u32;
                build(edge(i)..edge(i + 1))
            })
            .collect();
        let table = Table::assemble(items);
        let (blocks, mut fixes) = table.storage();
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
        values.write(0, bytemuck::cast_slice(pred))?;
        values.write(rows * 4, bytemuck::cast_slice(labels))?;
        Ok(Some(Self {
            blocks,
            fixes,
            values,
            samples: 0,
            updates: 0,
        }))
    }
}
