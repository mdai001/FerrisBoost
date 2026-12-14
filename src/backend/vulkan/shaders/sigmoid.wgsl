// Requires shaderInt64. See Table::storage in table.rs. A zero result means
// the caller must use the host path. Both valid functions are strictly positive.
struct ExpBlock {
    constant: i64,
    linear: i64,
    quadratic: i64,
    base_count: u32,
    start: u32,
}
@group(0) @binding(4) var<storage, read> exp_blocks: array<ExpBlock>;
@group(0) @binding(5) var<storage, read> exp_fixes: array<vec2<u32>>;

fn lut_exp_bits(x: u32) -> u32 {
    let mag = x & 0x7fffffffu;
    if mag < 0x33000000u || mag >= 0x41800000u { return 0u; }
    let id = (x >> 31u) * 118784u + ((mag - 0x33000000u) >> 11u);
    let index = mag & 2047u;
    let b = exp_blocks[id];
    var lo = b.start;
    var hi = lo + (b.base_count & 4095u);
    while lo < hi {
        let mid = (lo + hi) >> 1u;
        let fix = exp_fixes[mid];
        if fix.x == index { return fix.y; }
        if fix.x < index { lo = mid + 1u; } else { hi = mid; }
    }
    let t = i64(i32(index) - 1024);
    let q = b.constant + t * (b.linear + t * b.quadratic);
    return (b.base_count & 0x7f800000u) + u32((q + (i64(1) << 35u)) >> 36u);
}

// Compute RN32(1 / RN32(1 + e)) from lut_exp_bits(-margin), with both
// operations rounded to nearest, ties to even. No floating point operations.
fn lut_sigmoid_from_exp(e: u32) -> u32 {
    if e == 0u { return 0u; }
    let hidden = 0x800000u;
    let m = hidden | (e & 0x7fffffu);
    let biased = e >> 23u;
    var power = 0u;
    var d = 0u;
    if biased < 127u {
        // 1..24 bits fall off when aligning e to the exponent of one.
        let shift = 127u - biased;
        let half_unit = 1u << (shift - 1u);
        d = hidden + ((m + half_unit - 1u + ((m >> shift) & 1u)) >> shift);
    } else {
        // e is below 2^24, so one aligns exactly before normalization.
        power = biased - 127u;
        d = m + (hidden >> power);
    }
    if d >= 0x1000000u {
        d = (d + ((d >> 1u) & 1u)) >> 1u;
        power += 1u;
    }
    // Output significand is round(2^47 / d). An exact tie would require
    // (2q + 1)*d = 2^48, impossible for 2^23 <= d < 2^24.
    if d == hidden { return (127u - power) << 23u; }
    var rem = hidden;
    var q = 0u;
    for (var step = 0u; step < 24u; step++) {
        let twice = rem << 1u;
        let take = twice >= d;
        rem = select(twice, twice - d, take);
        q = (q << 1u) | u32(take);
    }
    q += u32((rem << 1u) >= d);
    return ((125u - power) << 23u) + q;
}

fn lut_sigmoid_bits(margin: u32) -> u32 {
    return lut_sigmoid_from_exp(lut_exp_bits(margin ^ 0x80000000u));
}

// The first half holds mutable training margins. The second half contains
// immutable 0/1 labels. An invalid selected pair requests host recomputation
// through the existing maximum-magnitude summary, without an extra fence.
fn resident_pair(row:u32) -> vec2<u32> {
    let margin=pairs[row];
    let mag=margin & 0x7fffffffu;
    if mag>=0x41800000u { return vec2<u32>(0x7fc00000u); }
    var p=0x3f000000u;
    if mag>=0x33000000u { p=lut_sigmoid_bits(margin); }
    let y=pairs[params[4]+row];
    return logistic_pair(p | select(0u,0x80000000u,(y & 0x7fffffffu)!=0u));
}
