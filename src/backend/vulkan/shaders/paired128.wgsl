// Complete streamed columns only. Pair adjacent bins to amortize the
// scan and its two barriers over 256 bins with 128 lanes.
fn dense_bin(base: u32, i: u32, n: u32, word: u32, first: u32) -> Pair {
    if i >= n { return Pair(0u); }
    let parent = metadata.data[word + 2u];
    if parent == 0xffffffffu { return read_bin(base + i); }
    let size = metadata.prefix[2];
    let sibling = metadata.data[word + 3u];
    let compact = metadata.prefix[7] == 3u;
    let sibling_slot = select(sibling, sibling / 2u, compact);
    let bin = first + i;
    let v = subtract(parent_bin(parent * size + bin), read_bin(sibling_slot * size + bin));
    // A terminal tile has no children consuming its derived bins.
    if metadata.prefix[7] < 2u { current_hist[base + i] = v; }
    return v;
}

@compute @workgroup_size(128)
fn paired_score128(@builtin(workgroup_id) group: vec3<u32>,
                   @builtin(subgroup_id) sg: u32,
                   @builtin(subgroup_invocation_id) sl: u32,
                   @builtin(subgroup_size) width: u32) {
    let lane = sg * width + sl;
    let warps = 128u / width;
    let node = group.y;
    let features = metadata.prefix[1];
    let groups = min(features, 512u);
    let word = node * 8u;
    let total = Pair(metadata.data[word + 4u], metadata.data[word + 5u],
                     metadata.data[word + 6u], metadata.data[word + 7u]);
    if lane == 0u {
        shared_gain = node_gain(vec2<f64>(
            real_pair(total.x, total.y, metadata.inv_grad),
            real_pair(total.z, total.w, metadata.inv_hess)));
    }
    var candidate: Packet;
    for (var f = group.x; f < features; f += groups) {
        let first = offsets[f];
        let slot = select(node, node / 2u, metadata.prefix[7] == 3u);
        let base = slot * metadata.prefix[2] + first;
        let n = offsets[f + 1u] - first;
        var forward: Packet;
        var prefix = Pair(0u);
        for (var offset = 0u; offset < n; offset += 256u) {
            let i = offset + 2u * lane;
            let a = dense_bin(base, i, n, word, first);
            let b = dense_bin(base, i + 1u, n, word, first);
            let scanned = warp_scan(plus(a, b), sl, width);
            let active_a = u32(any(a != Pair(0u)));
            let active_b = u32(any(b != Pair(0u)));
            let local = subgroupExclusiveAdd(active_a + active_b);
            if sl == width - 1u {
                sums[sg] = scanned;
                nonempty[sg] = local + active_a + active_b;
            }
            // Publish sums and counts. All lanes have finished reading the
            // previous tile's packed cuts before any of them reuse the slots.
            workgroupBarrier();
            var part = Pair(0u);
            var pop = 0u;
            if sl < warps { part = sums[sl]; pop = nonempty[sl]; }
            let end = subgroupAdd(pop);
            let slot = subgroupShuffle(subgroupExclusiveAdd(pop), sg) + local;
            let acc = warp_scan(part, sl, warps);
            let prior = subgroupShuffle(subtract(acc, part), sg);
            let after = plus(prefix, plus(prior, scanned));
            prefix = plus(prefix, subgroupShuffle(acc, warps - 1u));
            // Recover both exact prefixes in cut order, even across carry.
            if active_a != 0u {
                cut_index[slot] = i + 1u;
                compact_left[slot] = subtract(after, b);
            }
            if active_b != 0u {
                cut_index[slot + active_a] = i + 2u;
                compact_left[slot + active_a] = after;
            }
            workgroupBarrier();
            for (var pos = lane; pos < end; pos += 128u) {
                let left = compact_left[pos];
                consider(&forward, f, cut_index[pos], 1u, left, subtract(total, left), shared_gain);
            }
        }
        candidate = better(candidate, forward);
    }
    // @score_reduce
}
