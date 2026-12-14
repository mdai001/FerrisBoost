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

@group(0) @binding(0) var<storage, read> bins: array<u32>;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> pairs: array<Pair>;
@group(0) @binding(3) var<storage, read> metadata: Metadata;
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
var<workgroup> nonempty: array<u32, 16>;
var<workgroup> cut_index: array<u32, 256>;
var<workgroup> compact_left: array<Pair, 256>;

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

// @score_entries
@compute @workgroup_size(256)
fn level_score(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(subgroup_id) sg: u32,
               @builtin(subgroup_invocation_id) sl: u32,
               @builtin(subgroup_size) width: u32) {
    score(group, sg, sl, width, false, 256u);
}

@compute @workgroup_size(256)
fn dense_score(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(subgroup_id) sg: u32,
               @builtin(subgroup_invocation_id) sl: u32,
               @builtin(subgroup_size) width: u32) {
    score(group, sg, sl, width, true, 256u);
}

@compute @workgroup_size(128)
fn level_score128(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(subgroup_id) sg: u32,
               @builtin(subgroup_invocation_id) sl: u32,
               @builtin(subgroup_size) width: u32) {
    score(group, sg, sl, width, false, 128u);
}

@compute @workgroup_size(128)
fn dense_score128(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(subgroup_id) sg: u32,
               @builtin(subgroup_invocation_id) sl: u32,
               @builtin(subgroup_size) width: u32) {
    score(group, sg, sl, width, true, 128u);
}

var<immediate> part: vec2<u32>;

fn score_stripe(group: vec3<u32>, sg: u32, sl: u32, width: u32, dense: bool, threads: u32) {
    let features = metadata.prefix[1];
    if part.y == 0u { return; }
    let begin = features * part.x / part.y;
    let end = features * (part.x + 1u) / part.y;
    if begin >= end { return; }
    // This path uses one group per feature. Keep wider blocks correct by
    // assigning the unstriped scorer to lane zero only.
    if features > 512u {
        if part.x == 0u { score(group, sg, sl, width, dense, threads); }
        return;
    }
    if group.x >= end - begin { return; }
    score(vec3<u32>(begin + group.x, group.y, group.z), sg, sl, width, dense, threads);
}
@compute @workgroup_size(256)
fn stripe_score(@builtin(workgroup_id) group: vec3<u32>,
                @builtin(subgroup_id) sg: u32,
                @builtin(subgroup_invocation_id) sl: u32,
                @builtin(subgroup_size) width: u32) {
    score_stripe(group, sg, sl, width, false, 256u);
}

@compute @workgroup_size(128)
fn stripe_score128(@builtin(workgroup_id) group: vec3<u32>,
                   @builtin(subgroup_id) sg: u32,
                   @builtin(subgroup_invocation_id) sl: u32,
                   @builtin(subgroup_size) width: u32) {
    score_stripe(group, sg, sl, width, false, 128u);
}

@compute @workgroup_size(256)
fn stripe_dense(@builtin(workgroup_id) group: vec3<u32>,
                @builtin(subgroup_id) sg: u32,
                @builtin(subgroup_invocation_id) sl: u32,
                @builtin(subgroup_size) width: u32) {
    score_stripe(group, sg, sl, width, true, 256u);
}

@compute @workgroup_size(128)
fn stripe_dense128(@builtin(workgroup_id) group: vec3<u32>,
                   @builtin(subgroup_id) sg: u32,
                   @builtin(subgroup_invocation_id) sl: u32,
                   @builtin(subgroup_size) width: u32) {
    score_stripe(group, sg, sl, width, true, 128u);
}
// Entry points use constants so drivers can remove the missing
// reduction and reverse candidates for proven complete feature tiles.
fn score(group: vec3<u32>, sg: u32, sl: u32, width: u32, dense: bool, threads: u32) {
    // Logical lane order defines contiguous cut ownership independently
    // of how the driver maps local invocation indices to subgroups.
    let lane = sg * width + sl;
    let warps = threads / width;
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
        var missing = Pair(0u);
        if !dense {
            var sum = Pair(0u);
            for (var i = lane; i < n; i += threads) {
                // One invocation owns each bin in both passes. A derived node
                // reads only the scanned sibling and retains its own bins for
                // the next depth. The histogram dispatch has already finished.
                let parent = metadata.data[word + 2u];
                var value: Pair;
                if parent == 0xffffffffu {
                    value = read_bin(base + i);
                } else {
                    let size = metadata.prefix[2];
                    let sibling = metadata.data[word + 3u];
                    let bin = offsets[f] + i;
                    value = subtract(parent_bin(parent * size + bin), read_bin(sibling * size + bin));
                    current_hist[base + i] = value;
                }

                sum = plus(sum, value);
            }
            sum = warp_scan(sum, sl, width);
            if sl == width - 1u { sums[sg] = sum; }
            workgroupBarrier();
            // Each subgroup scans the short list of subgroup totals. The
            // device must fit every total in one subgroup (width >= 16).
            var tile = Pair(0u);
            if sl < warps { tile = sums[sl]; }
            let inclusive = warp_scan(tile, sl, warps);
            let complete = subgroupShuffle(inclusive, warps - 1u);
            missing = subtract(total, complete);
            workgroupBarrier();
        }
        var forward: Packet;
        var reverse: Packet;
        var prefix = Pair(0u);
        for (var offset = 0u; offset < n; offset += threads) {
            let i = offset + lane;
            var v = Pair(0u);
            if i < n {
                let parent = metadata.data[word + 2u];
                if dense && parent != 0xffffffffu {
                    let size = metadata.prefix[2];
                    let sibling = metadata.data[word + 3u];
                    let bin = offsets[f] + i;
                    v = subtract(parent_bin(parent * size + bin), read_bin(sibling * size + bin));
                    // Final streaming scratch has no child consumer.
                    if metadata.prefix[7] != 2u { current_hist[base + i] = v; }
                } else {
                    v = read_bin(base + i);
                }
            }
            let scanned = warp_scan(v, sl, width);
            // Compact nonempty forward cuts in logical bin order. Reuse
            // the scan barriers to publish subgroup counts, then packets.
            // The next tile's first barrier protects these reads from reuse.
            let active_bin = u32(any(v != Pair(0u)));
            let local_pos = subgroupExclusiveAdd(active_bin);
            if sl == width - 1u {
                sums[sg] = scanned;
                nonempty[sg] = local_pos + active_bin;
            }
            workgroupBarrier();
            let parent_gain = shared_gain;
            var part = Pair(0u);
            var pop = 0u;
            if sl < warps { part = sums[sl]; pop = nonempty[sl]; }
            let end = subgroupAdd(pop);
            let rank_in_tile = subgroupShuffle(subgroupExclusiveAdd(pop), sg) + local_pos;
            // Only the first warps lanes contribute subgroup totals.
            let acc = warp_scan(part, sl, warps);
            let prior = subgroupShuffle(subtract(acc, part), sg);
            let after = plus(prefix, plus(prior, scanned));
            prefix = plus(prefix, subgroupShuffle(acc, warps - 1u));
            if active_bin != 0u {
                cut_index[rank_in_tile] = i + 1u;
                compact_left[rank_in_tile] = after;
            }
            workgroupBarrier();
            // Keep the original cut, including on the partial last tile.
            // Only the leading subgroups need to execute FP64 gain math.
            if lane < end {
                let left = compact_left[lane];
                consider(&forward, f, cut_index[lane], 1u, left, subtract(total, left), parent_gain);
            }
            if active_bin != 0u {
                if any(missing != Pair(0u)) {
                    let l = plus(subtract(after, v), missing);
                    var split: Packet;
                    consider(&split, f, i, 3u, l, subtract(total, l), parent_gain);
                    reverse = better(reverse, split);
                }
            }
        }
        candidate = better(candidate, better(forward, reverse));
    }
    // @score_reduce
    // Resolve within-lane ties before this point. Across lanes, forward
    // cuts win in ascending order and reverse cuts in descending order.
    // The winner retains its own full packet. Valid gains are positive.
    let ordinal = select(candidate.cut, 131072u - candidate.cut, candidate.flags == 3u);
    let rank = select(ordinal, 0x80000000u + lane, candidate.flags == 0u);
    let proposal = vec3<u32>(bitcast<u32>(candidate.gain), candidate.feature, rank);
    let best = warp_best(proposal);
    if sl == 0u { warp_keys[sg] = best; }
    workgroupBarrier();
    var key = vec3<u32>(0u, 0xffffffffu, 0xffffffffu);
    if sl < warps { key = warp_keys[sl]; }
    let final_key = warp_best(key);
    // All subgroups reduce the same keys. No broadcast through shared memory.
    // Groups can own multiple features. Match the complete winning key.
    if all(proposal == final_key) {
        winners[metadata.prefix[4] + node * groups + group.x] = candidate;
    }
    // @score_end
}

// Each feature belongs to one scoring group. Reduce only its winning
// key across subgroups and keep the full packet in the owning lane.
@compute @workgroup_size(64)
fn subgroup_winner(@builtin(workgroup_id) group: vec3<u32>,
                   @builtin(subgroup_id) sg: u32,
                   @builtin(subgroup_invocation_id) sl: u32,
                   @builtin(subgroup_size) width: u32) {
    let lane = sg * width + sl;
    let groups = min(metadata.prefix[1], 512u);
    let base = metadata.prefix[4] + group.x * groups;
    var candidate: Packet;
    for (var i = lane; i < groups; i += 64u) {
        candidate = better(candidate, winners[base + i]);
    }
    write_winner(group.x, candidate, sg, sl, width);
}

// One lane owns a short feature. Its derived bins are never read by
// another lane during this dispatch. The scanned sibling is immutable.
@compute @workgroup_size(64)
fn short_score(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(subgroup_id) sg: u32,
               @builtin(subgroup_invocation_id) sl: u32,
               @builtin(subgroup_size) width: u32) {
    let node = group.x;
    let f = sg * width + sl;
    var candidate: Packet;
    if f < metadata.prefix[1] {
        let word = node * 8u;
        let total = Pair(metadata.data[word + 4u], metadata.data[word + 5u],
                         metadata.data[word + 6u], metadata.data[word + 7u]);
        let gain = node_gain(vec2<f64>(
            real_pair(total.x, total.y, metadata.inv_grad),
            real_pair(total.z, total.w, metadata.inv_hess)));
        let size = metadata.prefix[2];
        let parent = metadata.data[word + 2u];
        let sibling = metadata.data[word + 3u];
        let first = offsets[f];
        let n = offsets[f + 1u] - first;
        let base = node * size + first;
        var sum = Pair(0u);
        for (var i = 0u; i < n; i++) {
            var v: Pair;
            if parent == 0xffffffffu {
                v = read_bin(base + i);
            } else {
                v = subtract(parent_bin(parent * size + first + i),
                             read_bin(sibling * size + first + i));
                current_hist[base + i] = v;
            }
            sum = plus(sum, v);
        }
        let missing = subtract(total, sum);
        var left = Pair(0u);
        var reverse: Packet;
        for (var i = 0u; i < n; i++) {
            let value = read_bin(base + i);
            if all(value == Pair(0u)) { continue; }
            if any(missing != Pair(0u)) {
                let l = plus(left, missing);
                var split: Packet;
                consider(&split, f, i, 3u, l, subtract(total, l), gain);
                reverse = better(reverse, split);
            }
            left = plus(left, value);
            consider(&candidate, f, i + 1u, 1u, left, subtract(total, left), gain);
        }
        candidate = better(candidate, reverse);
    }
    write_winner(node, candidate, sg, sl, width);
}

fn write_winner(node: u32, candidate: Packet, sg: u32, sl: u32, width: u32) {
    let lane = sg * width + sl;
    // Positive gains sort as unsigned bits. Empty candidates are zero,
    // so the lane ID also gives an empty node exactly one writer.
    let key = vec3<u32>(bitcast<u32>(candidate.gain), candidate.feature, lane);
    let best = warp_best(key);
    if sl == 0u { warp_keys[sg] = best; }
    workgroupBarrier();
    var partial = vec3<u32>(0u, 0xffffffffu, 0xffffffffu);
    if sl < 64u / width { partial = warp_keys[sl]; }
    let chosen = warp_best(partial);
    if lane == chosen.z { winners[node] = candidate; }
}
