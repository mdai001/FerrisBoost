enable wgpu_f64;

struct Parameters {
    grad_scale: f64,
    hess_scale: f64,
    count: u32,
    _padding: u32,
}

@group(0) @binding(0) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> params: Parameters;
@group(0) @binding(2) var<storage, read_write> fixed_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> summaries: array<u32>;

const WORD_BASE: f64 = 4294967296.0;
const ZERO_F64: f64 = 0.0;
const ONE_F64: f64 = 1.0;
const HALF_F64: f64 = 0.5;

// @quantize_arrays
var<workgroup> grad_low: array<u32, 128>;
var<workgroup> grad_high: array<u32, 128>;
var<workgroup> hess_low: array<u32, 128>;
var<workgroup> hess_high: array<u32, 128>;
var<workgroup> nonzero_bits: array<atomic<u32>, 4>;

// @quantize_convert
// Encode round(abs(v) * scale) in signed i64 two's-complement form, with
// ties away from zero to match Rust f64::round().
fn quantized_words(bits: u32, scale: f64) -> vec2<u32> {
    // Avoid converting a binary32 subnormal on devices that flush it to
    // zero. Its integer significand times 2^-149 is normal in binary64.
    let value = bits & 0x7fffffffu;
    var widened: f64;
    if value < 0x00800000u {
        widened = f64(value) * 1.401298464324817e-45;
    } else {
        widened = f64(bitcast<f32>(value));
    }
    let negative = (bits >> 31u) != 0u;
    let magnitude = widened * scale;
    let whole = floor(magnitude);
    let fraction = magnitude - whole;
    let rounded = whole + select(ZERO_F64, ONE_F64, fraction >= HALF_F64);
    let high_float = floor(rounded / WORD_BASE);
    var low = u32(rounded - high_float * WORD_BASE);
    var high = u32(high_float);

    if negative {
        let carry = select(0u, 1u, low == 0u);
        low = (~low) + 1u;
        high = (~high) + carry;
    }
    return vec2<u32>(low, high);
}

// @quantize_entry
@compute @workgroup_size(128)
fn quantize(@builtin(workgroup_id) group: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
            @builtin(num_workgroups) grid: vec3<u32>) {
    // The host may pad the second dispatch dimension. This condition is
    // workgroup-uniform and precedes all row, summary and workgroup accesses.
    let row_groups = params.count / 128u + u32(params.count % 128u != 0u);
    let logical_groups = max(1u, row_groups);
    let logical_group = group.x + group.y * grid.x;
    if logical_group >= logical_groups {
        return;
    }
    if lane < 4u {
        atomicStore(&nonzero_bits[lane], 0u);
    }
    workgroupBarrier();

    let row = logical_group * 128u + lane;
    var grad = vec2<u32>(0u, 0u);
    var hess = vec2<u32>(0u, 0u);
    if row < params.count {
        // @quantize_input
        let pair = pairs[row];
        grad = quantized_words(pair.x, params.grad_scale);
        hess = quantized_words(pair.y, params.hess_scale);
        // @quantize_store
        let base = row * 4u;
        fixed_words[base] = grad.x;
        fixed_words[base + 1u] = grad.y;
        fixed_words[base + 2u] = hess.x;
        fixed_words[base + 3u] = hess.y;
        if (grad.x | grad.y | hess.x | hess.y) != 0u {
            atomicOr(&nonzero_bits[lane / 32u], 1u << (lane % 32u));
        }
    }

    grad_low[lane] = grad.x;
    grad_high[lane] = grad.y;
    hess_low[lane] = hess.x;
    hess_high[lane] = hess.y;
    workgroupBarrier();

    var offset = 64u;
    loop {
        if offset == 0u {
            break;
        }
        if lane < offset {
            let gl = grad_low[lane];
            let gl_sum = gl + grad_low[lane + offset];
            grad_low[lane] = gl_sum;
            grad_high[lane] = grad_high[lane] + grad_high[lane + offset] + select(0u, 1u, gl_sum < gl);

            let hl = hess_low[lane];
            let hl_sum = hl + hess_low[lane + offset];
            hess_low[lane] = hl_sum;
            hess_high[lane] = hess_high[lane] + hess_high[lane + offset] + select(0u, 1u, hl_sum < hl);
        }
        workgroupBarrier();
        offset = offset / 2u;
    }

    if lane == 0u {
        let base = logical_group * 8u;
        summaries[base] = grad_low[0];
        summaries[base + 1u] = grad_high[0];
        summaries[base + 2u] = hess_low[0];
        summaries[base + 3u] = hess_high[0];
        summaries[base + 4u] = atomicLoad(&nonzero_bits[0]);
        summaries[base + 5u] = atomicLoad(&nonzero_bits[1]);
        summaries[base + 6u] = atomicLoad(&nonzero_bits[2]);
        summaries[base + 7u] = atomicLoad(&nonzero_bits[3]);
    }
}
