// Same bindings as the resident partition command. Words 8..14 hold
// scoring parameters unused here. Word 15 is the job count.
struct Metadata {
    prefix: array<u32, 16>,
    data: array<u32>,
}
@group(0) @binding(0) var<storage, read> bins: array<u32>;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read> metadata: Metadata;
@group(0) @binding(7) var<storage, read_write> arena: array<u32>;

fn level_row(index: u32) -> u32 {
    let src = metadata.prefix[5];
    if src == 0u { return metadata.data[metadata.prefix[4] * 8u + index]; }
    return arena[src + index];
}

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

// The previous scoring pass has finished consuming the winner buffer.
@group(0) @binding(6) var<storage, read_write> tile_offsets: array<u32>;
const LANES = 128u;
const ROWS = 4u;
var<workgroup> sums: array<array<u32, 128>, 2>;

// Jobs are sorted by exclusive end tile, including empty spans.
fn find_job(tile: u32) -> u32 {
    var low = 0u;
    var high = metadata.prefix[15];
    while low < high {
        let mid = (low + high) >> 1u;
        if tile < metadata.data[mid * 8u + 7u] {
            high = mid;
        } else {
            low = mid + 1u;
        }
    }
    return low * 8u;
}

fn goes_left(job: u32, row: u32) -> bool {
    let width = metadata.prefix[3];
    let bin = row_bin(metadata.data[job], row, width);
    return select(bin < metadata.data[job + 3u], metadata.data[job + 4u] != 0u,
                  bin == select(255u, 65535u, width == 2u));
}

@compute @workgroup_size(128)
fn partition_count(@builtin(workgroup_id) group: vec3<u32>,
                   @builtin(local_invocation_index) lane: u32) {
    let job = find_job(group.x);
    let base = (group.x - metadata.data[job + 6u]) * LANES * ROWS;
    let start = metadata.data[job + 1u];
    var total = 0u;
    for (var i = 0u; i < ROWS; i++) {
        let index = base + i * LANES + lane;
        if index < metadata.data[job + 2u] {
            total += u32(goes_left(job, level_row(start + index)));
        }
    }
    sums[0][lane] = total;
    workgroupBarrier();
    for (var n = LANES / 2u; n > 0u; n >>= 1u) {
        if lane < n { sums[0][lane] += sums[0][lane + n]; }
        workgroupBarrier();
    }
    if lane == 0u { tile_offsets[group.x] = sums[0][0]; }
}

@compute @workgroup_size(128)
fn partition_scan(@builtin(workgroup_id) group: vec3<u32>,
                  @builtin(local_invocation_index) lane: u32) {
    let job = group.x * 8u;
    let tile_start = metadata.data[job + 6u];
    let tile_end = metadata.data[job + 7u];
    let count = tile_end - tile_start;
    // Contiguous chunks keep the lane prefixes in tile order.
    let chunk = (count + LANES - 1u) / LANES;
    let first = tile_start + lane * chunk;
    let last = min(tile_end, first + chunk);
    var local_total = 0u;
    for (var t = first; t < last; t++) {
        local_total += tile_offsets[t];
    }

    sums[0][lane] = local_total;
    workgroupBarrier();
    var src = 0u;
    for (var step = 1u; step < LANES; step *= 2u) {
        var value = sums[src][lane];
        if lane >= step {
            value += sums[src][lane - step];
        }
        src = 1u - src;
        sums[src][lane] = value;
        workgroupBarrier();
    }

    var preceding = 0u;
    if lane > 0u {
        preceding = sums[src][lane - 1u];
    }
    var within = 0u;
    for (var t = first; t < last; t++) {
        let left_count = tile_offsets[t];
        tile_offsets[t] = preceding + within;
        within += left_count;
    }
    if lane == 0u {
        // Empty jobs have zero-length chunks and a zero total.
        arena[metadata.data[job + 5u]] = sums[src][LANES - 1u];
    }
}

// Scatter one tile using its exclusive left prefix and the job's total left
// count. Both the scanned and folded routes share this stable row ordering.
fn scatter_tile(job: u32, tile: u32, lane: u32,
                tile_prefix: u32, total_left: u32) {
    let start = metadata.data[job + 1u];
    let length = metadata.data[job + 2u];
    let tile_start = metadata.data[job + 6u];
    let base = ((tile - tile_start) * LANES + lane) * ROWS;
    var rows: array<u32, 4>;
    var flags = 0u;
    for (var i = 0u; i < ROWS; i++) {
        if base + i < length {
            rows[i] = level_row(start + base + i);
            flags |= u32(goes_left(job, rows[i])) << i;
        }
    }
    let count = countOneBits(flags);
    sums[0][lane] = count;
    workgroupBarrier();
    var src = 0u;
    for (var step = 1u; step < LANES; step *= 2u) {
        var value = sums[src][lane];
        if lane >= step { value += sums[src][lane - step]; }
        src = 1u - src;
        sums[src][lane] = value;
        workgroupBarrier();
    }
    let preceding = tile_prefix + sums[src][lane] - count;
    let dst = metadata.prefix[6] + start;
    var left = dst + preceding;
    var right = dst + total_left + (base - preceding);
    for (var i = 0u; i < ROWS; i++) {
        if base + i < length {
            if (flags & (1u << i)) != 0u {
                arena[left] = rows[i];
                left++;
            } else {
                arena[right] = rows[i];
                right++;
            }
        }
    }
}

@compute @workgroup_size(128)
fn level_partition(@builtin(workgroup_id) group: vec3<u32>,
                   @builtin(local_invocation_index) lane: u32) {
    let job = find_job(group.x);
    let total_left = arena[metadata.data[job + 5u]];
    scatter_tile(job, group.x, lane, tile_offsets[group.x], total_left);
}

// Fold the per-job tile scan into scatter. This route is selected only for
// nonempty jobs with at most 512 tiles. Counts stay immutable after the count
// dispatch; each tile workgroup reduces its exclusive prefix and job total.
@compute @workgroup_size(128)
fn partition_fold(@builtin(workgroup_id) group: vec3<u32>,
                  @builtin(local_invocation_index) lane: u32) {
    let job = find_job(group.x);
    let tile_start = metadata.data[job + 6u];
    let tile_end = metadata.data[job + 7u];
    var before = 0u;
    var total_left = 0u;
    for (var tile = tile_start + lane; tile < tile_end; tile += LANES) {
        let count = tile_offsets[tile];
        total_left += count;
        if tile < group.x {
            before += count;
        }
    }
    sums[0][lane] = before;
    sums[1][lane] = total_left;
    workgroupBarrier();
    for (var stride = LANES / 2u; stride > 0u; stride >>= 1u) {
        if lane < stride {
            sums[0][lane] += sums[0][lane + stride];
            sums[1][lane] += sums[1][lane + stride];
        }
        workgroupBarrier();
    }
    let tile_prefix = sums[0][0];
    total_left = sums[1][0];
    // All lanes must capture the reduction before scatter_tile reuses sums.
    workgroupBarrier();

    if group.x == tile_start && lane == 0u {
        arena[metadata.data[job + 5u]] = total_left;
    }
    scatter_tile(job, group.x, lane, tile_prefix, total_left);
}
