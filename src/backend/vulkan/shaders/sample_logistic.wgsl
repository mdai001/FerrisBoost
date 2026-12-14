// Host sigmoid bits in the low 31 bits, binary label in the sign bit.
// Match binary32 round-to-nearest-even even on devices that flush subnormals.
@group(0) @binding(0) var<storage, read> pairs: array<u32>;

fn one_minus(p: u32) -> u32 {
    if p <= 0x33000000u { return 0x3f800000u; } // p <= 2^-25
    if p >= 0x3f000000u {
        // Exact subtraction in units of 2^-24, followed by normalization.
        let units = 0x3f800000u - p;
        if units == 0u { return 0u; }
        let top = 31u - countLeadingZeros(units);
        return ((top + 103u) << 23u) | ((units << (23u - top)) & 0x7fffffu);
    }
    // The result is in [0.5, 1]. Round the subtrahend to the same grid.
    let shift = 126u - (p >> 23u);
    let m = (p & 0x7fffffu) | 0x800000u;
    let units = (m + ((1u << (shift - 1u)) - 1u) + ((m >> shift) & 1u)) >> shift;
    return 0x3f800000u - units;
}

fn logistic_pair(word: u32) -> vec2<u32> {
    let p = word & 0x7fffffffu;
    if p > 0x3f800000u { return vec2<u32>(0x7fc00000u); }
    let c = one_minus(p);
    let grad = select(p, select(c | 0x80000000u, 0u, c == 0u), (word >> 31u) != 0u);
    let minimum = bitcast<u32>(1e-16f);
    if min(p, c) <= minimum { return vec2<u32>(grad, minimum); }

    // Round the full 48-bit product once, folding a possible carry into the exponent.
    let product = u64((p & 0x7fffffu) | 0x800000u) * u64((c & 0x7fffffu) | 0x800000u);
    let extra = u32(product >> 47u);
    let shift = 23u + extra;
    let bias = (u64(1u) << (shift - 1u)) - u64(1u) + ((product >> shift) & u64(1u));
    let mantissa = u32((product + bias) >> shift);
    let exponent = (p >> 23u) + (c >> 23u) + extra - 127u;
    let hess = ((exponent - 1u) << 23u) + mantissa;
    return vec2<u32>(grad, max(hess, minimum));
}
