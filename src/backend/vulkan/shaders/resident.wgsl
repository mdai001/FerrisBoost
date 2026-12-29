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
// Only the clear entry uses this binding view. One lane owns each
// scanned bin before the histogram dispatch performs atomic updates.
@group(0) @binding(4) var<storage, read_write> clear_bins: array<Pair>;
// @global
@group(0) @binding(5) var<storage, read> parent_hist: array<Pair>;
@group(0) @binding(6) var<storage, read_write> winners: array<Packet>;

@group(0) @binding(7) var<storage, read_write> arena: array<u32>;

fn level_row(index: u32) -> u32 {
    let src = metadata.prefix[5];
    if src == 0u { return metadata.data[metadata.prefix[4] * 8u + index]; }
    return arena[src + index];
}

// @partial
var<workgroup> candidates: array<Packet, 64>;

// @merge

fn row_bin(feature: u32, row: u32, bin_bytes: u32) -> u32 {
    let row_count = metadata.prefix[0];
    var slot = feature;
    if metadata.prefix[7] != 0u {
        slot = offsets[metadata.prefix[1] + 1u + feature];
    }
    let pos = slot * row_count + row;
    if bin_bytes == 2u {
        return (bins[pos >> 1u] >> ((pos & 1u) * 16u)) & 65535u;
    }
    return (bins[pos >> 2u] >> ((pos & 3u) * 8u)) & 255u;
}

// CUDA batched histogram geometry, four rows per lane. Keep columns
// independent so narrow streaming tiles can still fill the device.
fn accumulate_wide(index: u32, feature: u32, width: u32, base: u32) {
    let row = level_row(index);
    let p = pairs[row];
    if all(p == Pair(0u)) { return; }
    let bin = row_bin(feature, row, 2u);
    if bin < width {
        let dst = base + bin * 4u;
        add_global(dst, p.x, p.y);
        add_global(dst + 2u, p.z, p.w);
    }
}

@compute @workgroup_size(256)
fn level_hist_r4(@builtin(workgroup_id) group: vec3<u32>,
              @builtin(local_invocation_index) lane: u32) {
    let feature_count = metadata.prefix[1];
    let total_bins = metadata.prefix[2];
    let node_count = metadata.prefix[4];
    var node = group.z;
    var tile = group.x;
    if metadata.reserved != 0u {
        // Host validates the span and dispatches exactly one group per entry.
        let encoded = metadata.data[metadata.reserved + group.x];
        node = encoded & 255u;
        tile = encoded >> 8u;
    }
    let feature = group.y;
    if node >= node_count || feature >= feature_count {
        return;
    }
    let node_word = node * 8u;
    let row_start = metadata.data[node_word];
    let scan_count = metadata.data[node_word + 1u];
    let parent = metadata.data[node_word + 2u];
    if parent != 0xffffffffu {
        return;
    }
    let bin_start = offsets[feature];
    let width = offsets[feature + 1u] - bin_start;
    let hist_base = (node * total_bins + bin_start) * 4u;
    let start = tile * 1024u;
    if start >= scan_count { return; }
    let end = min(1024u, scan_count - start);
    let index = row_start + start + lane;
    if lane < end { accumulate_wide(index, feature, width, hist_base); }
    if lane + 256u < end { accumulate_wide(index + 256u, feature, width, hist_base); }
    if lane + 512u < end { accumulate_wide(index + 512u, feature, width, hist_base); }
    if lane + 768u < end { accumulate_wide(index + 768u, feature, width, hist_base); }
}

@compute @workgroup_size(64)
fn level_hist(@builtin(workgroup_id) group: vec3<u32>,
              @builtin(local_invocation_index) lane: u32) {
    let row_count = metadata.prefix[0];
    let feature_count = metadata.prefix[1];
    let total_bins = metadata.prefix[2];
    let bin_bytes = metadata.prefix[3];
    let node_count = metadata.prefix[4];
    var node = group.z;
    var tile = group.x;
    if metadata.reserved != 0u {
        // Host validates the span and dispatches exactly one group per entry.
        let encoded = metadata.data[metadata.reserved + group.x];
        node = encoded & 255u;
        tile = encoded >> 8u;
    }
    let feature = group.y;
    if node >= node_count || feature >= feature_count {
        return;
    }
    let node_word = node * 8u;
    let row_start = metadata.data[node_word];
    let scan_count = metadata.data[node_word + 1u];
    let parent = metadata.data[node_word + 2u];
    if parent != 0xffffffffu {
        return;
    }
    let bin_start = offsets[feature];
    let width = offsets[feature + 1u] - bin_start;
    let hist_base = (node * total_bins + bin_start) * 4u;
    let start = tile * 1024u;
    if start < scan_count {
        let end = start + min(1024u, scan_count - start);
        if bin_bytes == 1u {
            // WGSL initializes workgroup memory to zero. This entry
            // processes one tile per workgroup, so no reset is needed.
            for (var i = start + lane; i < end; i += 64u) {
                let row = level_row(row_start + i);
                let bin = row_bin(feature, row, bin_bytes);
                if bin < width {
                    let p = pairs[row];
                    add_partial(bin * 4u, p.x, p.y);
                    add_partial(bin * 4u + 2u, p.z, p.w);
                }
            }
            workgroupBarrier();
            for (var bin = lane; bin < width; bin += 64u) {
                let dst = hist_base + bin * 4u;
                // Only group zero contributes to this node. Overwrite even
                // empty bins because level_clear skips these spans.
                if scan_count <= 1024u {
                    store_partial(dst, bin * 4u);
                } else {
                    merge_partial(dst, bin * 4u);
                    merge_partial(dst + 2u, bin * 4u + 2u);
                }
            }
        } else {
            for (var i = start + lane; i < end; i += 64u) {
                let row = level_row(row_start + i);
                let bin = row_bin(feature, row, bin_bytes);
                if bin < width {
                    let p = pairs[row];
                    let dst = hist_base + bin * 4u;
                    add_global(dst, p.x, p.y);
                    add_global(dst + 2u, p.z, p.w);
                }
            }
        }
    }
}

// @scoring
fn subtract(a: Pair, b: Pair) -> Pair {
    return Pair(a.x - b.x, a.y - b.y - u32(a.x < b.x),
                a.z - b.z, a.w - b.w - u32(a.z < b.z));
}

// Subtracted siblings overwrite every bin during scoring, so clear only the
// live bins of nodes that accumulate rows.
fn clear_bin(node: u32, bin: u32, size: u32, stripe_end: u32) {
    if node >= metadata.prefix[4] || bin >= stripe_end || metadata.data[node * 8u + 2u] != 0xffffffffu {
        return;
    }
    let count = metadata.data[node * 8u + 1u];
    if metadata.prefix[3] == 1u && count > 0u && count <= 1024u { return; }
    let slot = select(node, node / 2u, metadata.prefix[7] == 3u);
    clear_bins[slot * size + bin] = Pair(0u);
}

@compute @workgroup_size(64)
fn level_clear(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(local_invocation_index) lane: u32) {
    let size = metadata.prefix[2];
    clear_bin(group.y, group.x * 64u + lane, size, size);
}

var<immediate> part: vec2<u32>;

// The indirect grid remains the full-block grid; each stripe offsets its
// starting bin and guards work beyond this feature interval.
@compute @workgroup_size(64)
fn stripe_clear(@builtin(workgroup_id) group: vec3<u32>,
                @builtin(local_invocation_index) lane: u32) {
    let features = metadata.prefix[1];
    if part.y == 0u { return; }
    let begin = features * part.x / part.y;
    let end = features * (part.x + 1u) / part.y;
    if begin >= end { return; }
    let size = metadata.prefix[2];
    let first_bin = offsets[begin];
    let last_bin = min(size, offsets[end]);
    let bin = first_bin + group.x * 64u + lane;
    clear_bin(group.y, bin, size, last_bin);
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
    let h = index * 4u;
    return Pair(atomicLoad(&current_hist[h]), atomicLoad(&current_hist[h + 1u]),
                atomicLoad(&current_hist[h + 2u]), atomicLoad(&current_hist[h + 3u]));
}

var<workgroup> shared_gain: f32;

@compute @workgroup_size(64)
fn level_score(@builtin(workgroup_id) group: vec3<u32>,
                @builtin(local_invocation_index) lane: u32) {
    score(group, lane, metadata.prefix[1]);
}

@compute @workgroup_size(64)
fn stripe_score(@builtin(workgroup_id) group: vec3<u32>,
                @builtin(local_invocation_index) lane: u32) {
    let features = metadata.prefix[1];
    if part.y == 0u { return; }
    let begin = features * part.x / part.y;
    let end = features * (part.x + 1u) / part.y;
    if begin >= end { return; }
    // The portable scorer has at most 512 independent winner slots. For a
    // wider block, let stripe zero run the original full scorer once.
    if features > 512u {
        if part.x == 0u { score(group, lane, features); }
        return;
    }
    if group.x >= end - begin { return; }
    score(vec3<u32>(begin + group.x, group.y, group.z), lane, end);
}

fn score(group: vec3<u32>, lane: u32, feature_end: u32) {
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
    for (var f = group.x; f < feature_end; f += groups) {
        let base = node * metadata.prefix[2] + offsets[f];
        let n = offsets[f + 1u] - offsets[f];
        let chunk = (n + 63u) / 64u;
        let start = lane * chunk;
        let end = min(n, start + chunk);
        var sum = Pair(0u);
        for (var i = start; i < end; i++) {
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
                let dst = (base + i) * 4u;
                atomicStore(&current_hist[dst], value.x);
                atomicStore(&current_hist[dst + 1u], value.y);
                atomicStore(&current_hist[dst + 2u], value.z);
                atomicStore(&current_hist[dst + 3u], value.w);
            }
            sum = plus(sum, value);
        }
        sums[lane] = sum;
        for (var step = 1u; step < 64u; step *= 2u) {
            workgroupBarrier();
            if lane >= step { sum = plus(sum, sums[lane - step]); }
            workgroupBarrier();
            sums[lane] = sum;
        }
        workgroupBarrier();
        let missing = subtract(total, sums[63]);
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
            let value = read_bin(base + i);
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
    reduce_group(lane, candidate);
    if lane == 0u {
        winners[metadata.prefix[4] + node * groups + group.x] = candidates[0];
    }
}
@compute @workgroup_size(64)
fn level_winner(@builtin(workgroup_id) group: vec3<u32>,
                @builtin(local_invocation_index) lane: u32) {
    let groups = min(metadata.prefix[1], 512u);
    let base = metadata.prefix[4] + group.x * groups;
    var candidate: Packet;
    for (var i = lane; i < groups; i += 64u) {
        candidate = better(candidate, winners[base + i]);
    }
    reduce_group(lane, candidate);
    if lane == 0u { winners[group.x] = candidates[0]; }
}

// The first 128 words contain left counts. Two row arenas follow.
// Each workgroup owns one disjoint span and writes the opposite generation.
var<workgroup> ranks: array<u32, 128>;

@compute @workgroup_size(128)
fn level_partition(@builtin(workgroup_id) group: vec3<u32>,
                   @builtin(local_invocation_index) lane: u32) {
    let job = group.x * 8u;
    let feature = metadata.data[job];
    let start = metadata.data[job + 1u];
    let length = metadata.data[job + 2u];
    let cut = metadata.data[job + 3u];
    let missing_left = metadata.data[job + 4u] != 0u;
    let slot = metadata.data[job + 5u];
    let width = metadata.prefix[3];
    let missing = select(255u, 65535u, width == 2u);
    let dst = metadata.prefix[6] + start;
    var left = 0u;
    for (var base = 0u; base < length; base += 128u) {
        let index = base + lane;
        var row = 0u;
        var take = false;
        if index < length {
            row = level_row(start + index);
            let bin = row_bin(feature, row, width);
            take = select(bin < cut, missing_left, bin == missing);
            let category = metadata.data[job + 6u];
            if category != 0u && bin != missing {
                // The final 32 bytes of a rule packet hold the right-hand set.
                let mask = winners[category - 1u];
                let words = select(mask.right, mask.reserved_words, bin >= 128u);
                take = (words[(bin / 32u) % 4u] & (1u << (bin % 32u))) == 0u;
            }
        }
        var rank = u32(take);
        ranks[lane] = rank;
        for (var step = 1u; step < 128u; step *= 2u) {
            workgroupBarrier();
            if lane >= step { rank += ranks[lane - step]; }
            workgroupBarrier();
            ranks[lane] = rank;
        }
        workgroupBarrier();
        if index < length {
            if take {
                arena[dst + left + rank - 1u] = row;
            } else {
                arena[dst + length - 1u - (index - left - rank)] = row;
            }
        }
        left += ranks[127u];
        workgroupBarrier();
    }
    storageBarrier();
    for (var i = lane; i < (length - left) / 2u; i += 128u) {
        let a = dst + left + i;
        let b = dst + length - i - 1u;
        let tmp = arena[a];
        arena[a] = arena[b];
        arena[b] = tmp;
    }
    if lane == 0u { arena[slot] = left; }
}
