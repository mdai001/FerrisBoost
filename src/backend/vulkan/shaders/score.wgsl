enable wgpu_f64;

alias Pair = vec4<u32>;
struct Params {
    total: Pair,
    inv_scales: vec2<f64>,
    lambda_: f32,
    gamma: f32,
    min_child_weight: f32,
    feature_count: u32,
}
struct Packet {
    feature: u32, cut: u32, gain: f32, flags: u32,
    left: Pair, right: Pair, reserved_words: vec4<u32>,
}
@group(0) @binding(0) var<storage, read> params: Params;
@group(0) @binding(1) var<storage, read> hist: array<Pair>;
@group(0) @binding(2) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> group_best: array<Packet>;
@group(0) @binding(4) var<storage, read_write> winner: Packet;

fn plus(a: Pair, b: Pair) -> Pair {
    let g = a.x + b.x;
    let h = a.z + b.z;
    return Pair(g, a.y + b.y + u32(g < a.x), h, a.w + b.w + u32(h < a.z));
}

fn minus(a: Pair, b: Pair) -> Pair {
    return Pair(a.x - b.x, a.y - b.y - u32(a.x < b.x),
                a.z - b.z, a.w - b.w - u32(a.z < b.z));
}

fn real_pair(p: Pair) -> vec2<f64> {
    // The signed upper limb times 2^32 is exact. Adding the low limb
    // rounds once, as in Rust's i64-to-f64 cast.
    let hi = vec2<f64>(bitcast<vec2<i32>>(p.yw));
    return (hi * 4294967296.0 + vec2<f64>(p.xz)) * params.inv_scales;
}

// Default unbounded given-weight evaluator, matching the CPU and CUDA stages.
fn node_gain(v: vec2<f64>) -> f32 {
    if v.y <= 0.0 { return 0.0; }
    let denom = v.y + f64(params.lambda_);
    let max_weight = bitcast<f32>(0x7f7fffffu);
    let w = clamp(f32(-v.x / denom), -max_weight, max_weight);
    let square = w * w;
    let linear = (2.0 * v.x) * f64(w);
    let quadratic = denom * f64(square);
    return f32(-((linear + quadratic) + 0.0));
}

fn consider(best: ptr<function, Packet>, feature: u32, cut: u32, flags: u32,
            left: Pair, right: Pair, parent_gain: f32) {
    let l = real_pair(left);
    let r = real_pair(right);
    let mcw = f64(params.min_child_weight);
    if l.y > 0.0 && r.y > 0.0 && l.y >= mcw && r.y >= mcw {
        let children = node_gain(l) + node_gain(r);
        let improvement = children - parent_gain;
        let loss = f32(f64(improvement) - f64(params.gamma));
        if loss > 1e-6 && loss > (*best).gain {
            *best = Packet(feature, cut, loss, flags, left, right, vec4<u32>(0u));
        }
    }
}

// Each workgroup scores one feature at a time. Preserve the serial order
// for equal gains, including the reverse scan for missing values.
fn better(a: Packet, b: Packet) -> Packet {
    if b.gain != a.gain { return select_packet(a, b, b.gain > a.gain); }
    if b.feature != a.feature { return select_packet(a, b, b.feature < a.feature); }
    if b.flags != a.flags { return select_packet(a, b, b.flags < a.flags); }
    return select_packet(a, b, select((b.cut < a.cut), (b.cut > a.cut), a.flags == 3u));
}

fn select_packet(a: Packet, b: Packet, use_b: bool) -> Packet {
    if use_b { return b; }
    return a;
}

var<workgroup> sums: array<Pair, 64>;

var<workgroup> candidates: array<Packet, 64>;

fn reduce_group(lane: u32, candidate: Packet) {
    candidates[lane] = candidate;
    workgroupBarrier();
    for (var step = 32u; step > 0u; step >>= 1u) {
        if lane < step {
            candidates[lane] = better(candidates[lane], candidates[lane + step]);
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(64)
fn score(@builtin(local_invocation_index) lane: u32,
         @builtin(workgroup_id) group: vec3<u32>,
         @builtin(num_workgroups) grid: vec3<u32>) {
    let slot = group.x + group.y * grid.x;
    // Recorded capacities can exceed this call's active feature count.
    let features = params.feature_count;
    let groups = min(features, 512u);
    let total = params.total;
    let shared_gain = node_gain(real_pair(total));
    var candidate: Packet;
    for (var f = slot; f < features; f += groups) {
        let base = offsets[f];
        let n = offsets[f + 1u] - offsets[f];
        let chunk = (n + 63u) / 64u;
        let start = lane * chunk;
        let end = min(n, start + chunk);
        var sum = Pair(0u);
        for (var i = start; i < end; i++) {
            sum = plus(sum, hist[base + i]);
        }
        sums[lane] = sum;
        for (var step = 1u; step < 64u; step *= 2u) {
            workgroupBarrier();
            if lane >= step { sum = plus(sum, sums[lane - step]); }
            workgroupBarrier();
            sums[lane] = sum;
        }
        workgroupBarrier();
        let missing = minus(total, sums[63]);
        var left = Pair(0u);
        if lane > 0u { left = sums[lane - 1u]; }
        workgroupBarrier();
        let parent_gain = shared_gain;
        var forward: Packet;
        var reverse: Packet;
        for (var i = start; i < end; i++) {
            // A zero bin duplicates the previous forward cut and the next
            // reverse cut. Both win ties over this one, even across lanes.
            // At either boundary the unpaired cut has an empty child.
            let value = hist[base + i];
            if all(value == Pair(0u)) { continue; }
            if any(missing != Pair(0u)) {
                let l = plus(left, missing);
                var split: Packet;
                consider(&split, f, i, 3u, l, minus(total, l), parent_gain);
                reverse = better(reverse, split);
            }
            left = plus(left, value);
            consider(&forward, f, i + 1u, 1u, left, minus(total, left), parent_gain);
        }
        candidate = better(candidate, better(forward, reverse));
    }
    reduce_group(lane, candidate);
    if lane == 0u {
        if slot < groups {
            group_best[slot] = candidates[0];
        }
    }
}

@compute @workgroup_size(64)
fn score_winner(@builtin(local_invocation_index) lane: u32) {
    let count = min(params.feature_count, 512u);
    var best: Packet;
    for (var i = lane; i < count; i += 64u) {
        best = better(best, group_best[i]);
    }
    reduce_group(lane, best);
    if lane == 0u {
        winner = candidates[0];
    }
}
