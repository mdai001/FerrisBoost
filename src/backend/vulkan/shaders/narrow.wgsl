// Resident metadata, row lookup and accumulator helpers are supplied
// by build_vulkan_histograms.py. One workgroup owns a 1024-row tile and
// up to 255 consecutive bins. Features crossing a boundary are read by
// both groups, but each destination bin has a single owner per row tile.
const TILE_BINS = 255u;

fn first_feature(begin: u32, count: u32) -> u32 {
    if begin == 0u { return 0u; }
    var lo = 0u;
    var hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2u;
        if offsets[mid + 1u] <= begin { lo = mid + 1u; }
        else { hi = mid; }
    }
    return lo;
}

struct Sample {
    row: u32,
    value: Pair,
}

fn load_sample(start: u32, index: u32, length: u32) -> Sample {
    if index >= length { return Sample(0u, Pair(0u)); }
    let row = level_row(start + index);
    return Sample(row, pairs[row]);
}

fn accumulate(s: Sample, base: u32, width: u32, offset: u32, size: u32) {
    if all(s.value == Pair(0u)) { return; }
    let pos = base + s.row;
    let bin = (bins[pos >> 2u] >> ((pos & 3u) * 8u)) & 255u;
    // A feature may start before this tile. Unsigned wrap sends bins
    // before its first bin outside the guarded interval.
    let local = offset + bin;
    if bin < width && local < size {
        add_partial(local * 4u, s.value.x, s.value.y);
        add_partial(local * 4u + 2u, s.value.z, s.value.w);
    }
}

@compute @workgroup_size(256)
fn narrow_hist(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(local_invocation_index) lane: u32) {
    var node = group.z;
    var tile = group.x;
    if metadata.reserved != 0u {
        let encoded = metadata.data[metadata.reserved + group.x];
        node = encoded & 255u;
        tile = encoded >> 8u;
    }
    let job = node * 8u;
    let count = metadata.data[job + 1u];
    let start = tile * 1024u;
    if metadata.data[job + 2u] != 0xffffffffu || start >= count { return; }
    let length = min(count - start, 1024u);
    let row_start = metadata.data[job] + start;
    let features = metadata.prefix[1];
    let bins_per_node = metadata.prefix[2];
    let first = group.y * TILE_BINS;
    let size = min(bins_per_node - first, TILE_BINS);
    let limit = first + size;
    // Keep four independent loads in flight across all selected columns.
    let a = load_sample(row_start, lane, length);
    let b = load_sample(row_start, lane + 256u, length);
    let c = load_sample(row_start, lane + 512u, length);
    let d = load_sample(row_start, lane + 768u, length);
    for (var f = first_feature(first, features); f < features; f++) {
        let begin = offsets[f];
        if begin >= limit { break; }
        let width = offsets[f + 1u] - begin;
        var slot = f;
        if metadata.prefix[7] != 0u { slot = offsets[features + 1u + f]; }
        let base = slot * metadata.prefix[0];
        accumulate(a, base, width, begin - first, size);
        accumulate(b, base, width, begin - first, size);
        accumulate(c, base, width, begin - first, size);
        accumulate(d, base, width, begin - first, size);
    }
    workgroupBarrier();
    if lane < size {
        let dst = (node * bins_per_node + first + lane) * 4u;
        // level_clear omits exactly the nonempty single-tile nodes.
        if count <= 1024u {
            store_partial(dst, lane * 4u);
        } else {
            merge_partial(dst, lane * 4u);
            merge_partial(dst + 2u, lane * 4u + 2u);
        }
    }
}
