enable wgpu_f64;

alias Pair = vec4<u32>;
struct Packet {
    feature: u32,
    cut: u32,
    gain: f32,
    flags: u32,
    left: Pair,
    right: Pair,
    reserved_words: vec4<u32>,
}
struct Metadata {
    prefix: array<u32, 8>,
    inv_grad: f64,
    inv_hess: f64,
    lambda_: f32,
    gamma: f32,
    min_child_weight: f32,
    reserved: u32,
    data: array<u32>,
}

@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read> metadata: Metadata;
// Histogram accumulation is complete. Each lane owns its derived bins.
@group(0) @binding(4) var<storage, read_write> current_hist: array<Pair>;
@group(0) @binding(5) var<storage, read> parent_hist: array<Pair>;
@group(0) @binding(6) var<storage, read_write> winners: array<Packet>;

fn subtract(a: Pair, b: Pair) -> Pair {
    return Pair(a.x - b.x, a.y - b.y - u32(a.x < b.x),
                a.z - b.z, a.w - b.w - u32(a.z < b.z));
}

fn plus(a: Pair, b: Pair) -> Pair {
    let g = a.x + b.x;
    let h = a.z + b.z;
    return Pair(g, a.y + b.y + u32(g < a.x), h, a.w + b.w + u32(h < a.z));
}

fn real_pair(low: u32, high: u32, inv_scale: f64) -> f64 {
    let hi = f64(bitcast<i32>(high));
    return (hi * 4294967296.0 + f64(low)) * inv_scale;
}

fn node_gain(v: vec2<f64>) -> f32 {
    if v.y <= 0.0 {
        return 0.0;
    }
    let denom = v.y + f64(metadata.lambda_);
    let max_weight = bitcast<f32>(0x7f7fffffu);
    let weight = clamp(f32(-v.x / denom), -max_weight, max_weight);
    let square = weight * weight;
    let linear = (2.0 * v.x) * f64(weight);
    let quadratic = denom * f64(square);
    return f32(-((linear + quadratic) + 0.0));
}

fn consider(best: ptr<function, Packet>, feature: u32, cut: u32, flags: u32,
            left: Pair, right: Pair, parent_gain: f32) {
    let l = vec2<f64>(real_pair(left.x, left.y, metadata.inv_grad),
                      real_pair(left.z, left.w, metadata.inv_hess));
    let r = vec2<f64>(real_pair(right.x, right.y, metadata.inv_grad),
                      real_pair(right.z, right.w, metadata.inv_hess));
    let mcw = f64(metadata.min_child_weight);
    if l.y > 0.0 && r.y > 0.0 && l.y >= mcw && r.y >= mcw {
        let children = node_gain(l) + node_gain(r);
        let improvement = children - parent_gain;
        let loss = f32(f64(improvement) - f64(metadata.gamma));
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

// Word 6 is used by partitioning only in its own dispatch. Streamed
// scoring sets it when the parent uses the compact 64-bin directory.
fn parent_bin(bin: u32) -> Pair {
    if metadata.prefix[6] == 0u { return parent_hist[bin]; }
    let header = parent_hist[1u + (bin >> 6u)];
    let high = (bin & 32u) != 0u;
    let mask = select(header.x, header.y, high);
    let bit = 1u << (bin & 31u);
    if (mask & bit) == 0u { return Pair(0u); }
    let rank = countOneBits(mask & (bit - 1u)) + select(0u, countOneBits(header.x), high);
    return parent_hist[header.z + rank];
}

fn read_bin(index: u32) -> Pair {
    return current_hist[index];
}

var<workgroup> shared_gain: f32;

var<workgroup> warp_keys: array<vec3<u32>, 16>;
var<workgroup> chosen: u32;

fn warp_scan(v: Pair, sl: u32, width: u32) -> Pair {
    var out = v;
    for (var step = 1u; step < width; step *= 2u) {
        let prev = subgroupShuffleUp(out, step);
        if sl >= step { out = plus(out, prev); }
    }
    return out;
}

fn warp_best(key: vec3<u32>) -> vec3<u32> {
    let g = subgroupMax(key.x);
    let f = subgroupMin(select(0xffffffffu, key.y, key.x == g));
    let r = subgroupMin(select(0xffffffffu, key.z, key.x == g && key.y == f));
    return vec3<u32>(g, f, r);
}

// Each invocation owns consecutive bins, in ascending cut order.
fn pair_bin(f: u32, i: u32, base: u32, word: u32, n: u32) -> Pair {
    if i >= n { return Pair(0u); }
    let parent = metadata.data[word + 2u];
    if parent == 0xffffffffu { return read_bin(base + i); }
    let size = metadata.prefix[2];
    let sibling = metadata.data[word + 3u];
    let bin = offsets[f] + i;
    let value = subtract(parent_bin(parent * size + bin), read_bin(sibling * size + bin));
    current_hist[base + i] = value;
    return value;
}

fn pair_cut(f: u32, i: u32, value: Pair, left: Pair, total: Pair,
            missing: Pair, gain: f32) -> Packet {
    var best: Packet;
    if all(value == Pair(0u)) { return best; }
    let after = plus(left, value);
    consider(&best, f, i + 1u, 1u, after, subtract(total, after), gain);
    if any(missing != Pair(0u)) {
        let rev = plus(left, missing);
        // Only strictly better reverse candidates can beat the forward cut.
        consider(&best, f, i, 3u, rev, subtract(total, rev), gain);
    }
    return best;
}

fn write_best(dst: u32, candidate: Packet, lane: u32, sg: u32,
              sl: u32, warps: u32, lanes: u32) {
    // Resolve within-lane ties before this point. Across lanes, forward
    // cuts win in ascending order and reverse cuts in descending order.
    // The winner retains its own full packet. Valid gains are positive.
    let rank = select(lane, 2u * lanes - 1u - lane, candidate.flags == 3u);
    let best = warp_best(vec3<u32>(bitcast<u32>(candidate.gain), candidate.feature, rank));
    if sl == 0u { warp_keys[sg] = best; }
    workgroupBarrier();
    var key = vec3<u32>(0u, 0xffffffffu, 0xffffffffu);
    if sl < warps { key = warp_keys[sl]; }
    let final_key = warp_best(key);
    if lane == 0u { chosen = final_key.z; }
    workgroupBarrier();
    if rank == chosen {
        winners[dst] = candidate;
    }
}

@compute @workgroup_size(128)
fn level_score128(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(subgroup_id) sg: u32,
               @builtin(subgroup_invocation_id) sl: u32,
               @builtin(subgroup_size) width: u32) {
    let lane = sg * width + sl;
    let warps = 128u / width;
    let node = group.y;
    let groups = metadata.prefix[1];
    let word = node * 8u;
    let total = Pair(metadata.data[word + 4u], metadata.data[word + 5u],
                     metadata.data[word + 6u], metadata.data[word + 7u]);
    if lane == 0u {
        shared_gain = node_gain(vec2<f64>(
            real_pair(total.x, total.y, metadata.inv_grad),
            real_pair(total.z, total.w, metadata.inv_hess)));
    }
    let f = group.x;
    let base = node * metadata.prefix[2] + offsets[f];
    let n = offsets[f + 1u] - offsets[f];
    let start = lane * 2u;
    let first = pair_bin(f, start, base, word, n);
    let second = pair_bin(f, start + 1u, base, word, n);
    let local = plus(first, second);
    let sum = warp_scan(local, sl, width);
    if sl == width - 1u { sums[sg] = sum; }
    workgroupBarrier();
    var tile = Pair(0u);
    if sl < warps { tile = sums[sl]; }
    let inclusive = warp_scan(tile, sl, width);
    let carry = subgroupShuffle(subtract(inclusive, tile), sg);
    let complete = subgroupShuffle(inclusive, warps - 1u);
    let missing = subtract(total, complete);
    let left = plus(carry, subtract(sum, local));
    let a = pair_cut(f, start, first, left, total, missing, shared_gain);
    let b = pair_cut(f, start + 1u, second, plus(left, first), total, missing, shared_gain);
    let candidate = better(a, b);
    write_best(metadata.prefix[4] + node * groups + group.x, candidate, lane, sg, sl, warps, 128u);
}

@compute @workgroup_size(256)
fn level_score(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(subgroup_id) sg: u32,
               @builtin(subgroup_invocation_id) sl: u32,
               @builtin(subgroup_size) width: u32) {
    // Logical lane order defines contiguous cut ownership independently
    // of how the driver maps local invocation indices to subgroups.
    let lane = sg * width + sl;
    let warps = 256u / width;
    let node = group.y;
    let features = metadata.prefix[1];
    let groups = min(features, 512u);
    let word = node * 8u;
    let total = Pair(metadata.data[word + 4u], metadata.data[word + 5u],
                     metadata.data[word + 6u], metadata.data[word + 7u]);
    // Every feature in this workgroup belongs to the same node. The
    // prefix scan's first barrier publishes this value before scoring.
    if lane == 0u {
        shared_gain = node_gain(vec2<f64>(
            real_pair(total.x, total.y, metadata.inv_grad),
            real_pair(total.z, total.w, metadata.inv_hess)));
    }
    var candidate: Packet;
    for (var f = group.x; f < features; f += groups) {
        let base = node * metadata.prefix[2] + offsets[f];
        let n = offsets[f + 1u] - offsets[f];
        let chunk = (n + 256u - 1u) / 256u;
        let start = lane * chunk;
        let end = min(n, start + chunk);
        var own = Pair(0u);
        var sum = Pair(0u);
        for (var i = start; i < end; i++) {
            // One invocation owns each bin in both passes. A derived node
            // reads only the scanned sibling and retains its own bins for
            // the next depth. The histogram dispatch has already finished.
            let value = pair_bin(f, i, base, word, n);
            own = value;
            sum = plus(sum, value);
        }
        let local = sum;
        sum = warp_scan(sum, sl, width);
        if sl == width - 1u { sums[sg] = sum; }
        workgroupBarrier();
        // Each subgroup scans the short list of subgroup totals. The
        // device must fit every total in one subgroup (width >= 16).
        var tile = Pair(0u);
        if sl < warps { tile = sums[sl]; }
        let inclusive = warp_scan(tile, sl, width);
        let before = subtract(inclusive, tile);
        let carry = subgroupShuffle(before, sg);
        let complete = subgroupShuffle(inclusive, warps - 1u);
        let missing = subtract(total, complete);
        var left = plus(carry, subtract(sum, local));
        workgroupBarrier();
        let parent_gain = shared_gain;
        var forward: Packet;
        var reverse: Packet;
        for (var i = start; i < end; i++) {
            // A zero bin duplicates the previous forward cut and the next
            // reverse cut. Both win ties over this one, even across lanes.
            // At either boundary the unpaired cut has an empty child.
            // At 256 threads a 255-bin feature needs no second load.
            var value = own;
            if i + 1u < end { value = read_bin(base + i); }
            if all(value == Pair(0u)) { continue; }
            if any(missing != Pair(0u)) {
                let l = plus(left, missing);
                var split: Packet;
                consider(&split, f, i, 3u, l, subtract(total, l), parent_gain);
                reverse = better(reverse, split);
            }
            left = plus(left, value);
            consider(&forward, f, i + 1u, 1u, left, subtract(total, left), parent_gain);
        }
        candidate = better(candidate, better(forward, reverse));
    }
    write_best(metadata.prefix[4] + node * groups + group.x, candidate, lane, sg, sl, warps, 256u);
}
