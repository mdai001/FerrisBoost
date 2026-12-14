// Input and output alias one four-word slot per row. The mask pass stores
// the two original binary32 words before this pass consumes them.
struct Parameters {
    key: vec4<u32>,
    count: u32,
    offset: u32,
}

@group(0) @binding(0) var<storage, read> arena: array<u32>;
@group(0) @binding(1) var<storage, read> params: Parameters;
@group(0) @binding(2) var<storage, read_write> fixed_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> summaries: array<u32>;

// abs(x) = significand * 2^(max(e, 1) - 150). The scale is a power of
// two with a biased binary64 exponent. Using the bits directly preserves
// subnormals even on hardware that flushes binary32 arithmetic to zero.
fn scaled_words(bits: u32, biased: u32) -> vec2<u32> {
    let e = (bits >> 23u) & 255u;
    let m = (bits & 0x7fffffu) | select(0u, 0x800000u, e != 0u);
    let shift = i32(max(e, 1u) + biased) - 1173;
    // A nonfinite maximum has biased == 0 and is rejected on the host.
    if m == 0u || shift < -24 || biased == 0u { return vec2<u32>(0u); }
    var magnitude: u64;
    if shift >= 0 {
        // Row-count scaling keeps the largest magnitude at or below 2^62.
        magnitude = u64(m) << u32(shift);
    } else {
        // Add half the discarded unit before truncation, then restore sign.
        let drop = u32(-shift);
        magnitude = u64((m + (1u << (drop - 1u))) >> drop);
    }
    let value = select(magnitude, u64(0u) - magnitude, bits >> 31u != 0u);
    return vec2<u32>(u32(value), u32(value >> 32u));
}

// @quantize_entry
        let i = row * 4u;
        grad = scaled_words(fixed_words[i], arena[7]);
        hess = scaled_words(fixed_words[i + 1u], arena[8]);
        // @quantize_store
