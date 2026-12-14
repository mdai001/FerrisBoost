// One workgroup combines the unsigned magnitudes emitted by sample_pairs.
// The first five arena words are reserved for the existing root reduction.
@group(0) @binding(0) var<storage, read> summaries: array<u32>;
@group(0) @binding(1) var<storage, read> params: array<u32>;
@group(0) @binding(2) var<storage, read_write> arena: array<u32>;

var<workgroup> partial: array<vec3<u32>, 128>;

// Return the biased f64 exponent of 2^floor(log2(2^62 / (n * bound))).
// The exact product of a 24-bit significand and u32 row count fits u64.
fn exponent(bits: u32, rows: u32) -> u32 {
    if bits == 0u { return 1023u; }
    if bits >= 0x7f800000u { return 0u; }
    let e = bits >> 23u;
    let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, e != 0u);
    let less = u64(significand) * u64(rows) - u64(1u);
    let hi = u32(less >> 32u);
    let width = select(32u - countLeadingZeros(u32(less)),
                       64u - countLeadingZeros(hi), hi != 0u);
    return 1023u + 62u + 150u - max(e, 1u) - width;
}

@compute @workgroup_size(128)
fn sample_bounds(@builtin(local_invocation_index) lane: u32) {
    let n = params[4];
    let groups = (n - 1u) / 128u + 1u;
    var high = vec2<u32>(0u);
    var selected = 0u;
    for (var g = lane; g < groups; g += 128u) {
        let i = g * 8u;
        high = max(high, vec2<u32>(summaries[i], summaries[i + 1u]));
        selected += summaries[i + 2u];
    }
    partial[lane] = vec3<u32>(high, selected);
    workgroupBarrier();
    for (var step = 64u; step > 0u; step >>= 1u) {
        if lane < step {
            let a = partial[lane];
            let b = partial[lane + step];
            partial[lane] = vec3<u32>(max(a.xy, b.xy), a.z + b.z);
        }
        workgroupBarrier();
    }
    if lane == 0u {
        let total = partial[0];
        arena[5] = total.x;
        arena[6] = total.y;
        arena[7] = exponent(total.x, n);
        arena[8] = exponent(total.y, n);
        arena[9] = total.z;
    }
}
