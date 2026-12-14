// Tiled stable partition with reusable row-membership masks. The host binds
// binding 6 as atomic u32 scratch:
//   words [0, tile_count)                    tile counts / exclusive offsets
//   words [tile_count, tile_count*17)        16 mask words per tile
// Binding 7 remains the row arena; no extra arena tail is required.
struct Metadata {
    prefix: array<u32, 16>,
    data: array<u32>,
}

@group(0) @binding(0) var<storage, read> bins: array<u32>;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read> metadata: Metadata;
@group(0) @binding(6) var<storage, read_write> tile_scratch: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> arena: array<u32>;

const LANES = 128u;
const ROWS_PER_LANE = 4u;
const ROWS_PER_TILE = LANES * ROWS_PER_LANE;
const MASK_WORDS = 16u;
var<workgroup> lane_sums: array<array<u32, 128>, 2>;
var<workgroup> tile_masks: array<atomic<u32>, 16>;

fn tile_count() -> u32 {
    let jobs = metadata.prefix[15];
    if jobs == 0u {
        return 0u;
    }
    return metadata.data[(jobs - 1u) * 8u + 7u];
}

fn level_row(index: u32) -> u32 {
    let src = metadata.prefix[5];
    if src == 0u {
        return metadata.data[metadata.prefix[4] * 8u + index];
    }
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
    let missing = select(255u, 65535u, width == 2u);
    return select(bin < metadata.data[job + 3u], metadata.data[job + 4u] != 0u,
                  bin == missing);
}

@compute @workgroup_size(128)
fn partition_count(@builtin(workgroup_id) group: vec3<u32>,
                   @builtin(local_invocation_index) lane: u32) {
    let job = find_job(group.x);
    let tile_count_total = tile_count();
    let base = (group.x - metadata.data[job + 6u]) * ROWS_PER_TILE;
    let start = metadata.data[job + 1u];
    let length = metadata.data[job + 2u];

    if lane < MASK_WORDS {
        atomicStore(&tile_masks[lane], 0u);
    }
    workgroupBarrier();

    var left_count = 0u;
    for (var i = 0u; i < ROWS_PER_LANE; i++) {
        let index = base + i * LANES + lane;
        if index < length {
            let row = level_row(start + index);
            if goes_left(job, row) {
                left_count++;
                let word = (index % ROWS_PER_TILE) >> 5u;
                let bit = 1u << (index & 31u);
                atomicOr(&tile_masks[word], bit);
            }
        }
    }

    lane_sums[0][lane] = left_count;
    workgroupBarrier();
    for (var step = LANES / 2u; step > 0u; step >>= 1u) {
        if lane < step {
            lane_sums[0][lane] += lane_sums[0][lane + step];
        }
        workgroupBarrier();
    }

    if lane < MASK_WORDS {
        let mask_word = atomicLoad(&tile_masks[lane]);
        let dst = tile_count_total + group.x * MASK_WORDS + lane;
        atomicStore(&tile_scratch[dst], mask_word);
    }
    if lane == 0u {
        atomicStore(&tile_scratch[group.x], lane_sums[0][0]);
    }
}

// One workgroup handles one job. Lanes scan contiguous chunks of tile counts
// in parallel, then write each tile's exclusive prefix in stable tile order.
@compute @workgroup_size(128)
fn partition_scan(@builtin(workgroup_id) group: vec3<u32>,
                  @builtin(local_invocation_index) lane: u32) {
    let jobs = metadata.prefix[15];
    if group.x >= jobs {
        return;
    }
    let job = group.x * 8u;
    let tile_start = metadata.data[job + 6u];
    let tile_end = metadata.data[job + 7u];
    let count = tile_end - tile_start;
    let chunk = (count + LANES - 1u) / LANES;
    let first = tile_start + lane * chunk;
    let last = min(tile_end, first + chunk);
    var local_total = 0u;
    for (var t = first; t < last; t++) {
        local_total += atomicLoad(&tile_scratch[t]);
    }

    lane_sums[0][lane] = local_total;
    workgroupBarrier();
    var src = 0u;
    for (var step = 1u; step < LANES; step *= 2u) {
        var value = lane_sums[src][lane];
        if lane >= step {
            value += lane_sums[src][lane - step];
        }
        src = 1u - src;
        lane_sums[src][lane] = value;
        workgroupBarrier();
    }

    var preceding = 0u;
    if lane > 0u {
        preceding = lane_sums[src][lane - 1u];
    }
    var within = 0u;
    for (var t = first; t < last; t++) {
        let left_count = atomicLoad(&tile_scratch[t]);
        atomicStore(&tile_scratch[t], preceding + within);
        within += left_count;
    }
    if lane == 0u {
        arena[metadata.data[job + 5u]] = lane_sums[src][LANES - 1u];
    }
}

@compute @workgroup_size(128)
fn level_partition(@builtin(workgroup_id) group: vec3<u32>,
                   @builtin(local_invocation_index) lane: u32) {
    let job = find_job(group.x);
    let start = metadata.data[job + 1u];
    let length = metadata.data[job + 2u];
    let tile_base = (group.x - metadata.data[job + 6u]) * ROWS_PER_TILE;
    let base = tile_base + lane * ROWS_PER_LANE;
    let mask_base = tile_count() + group.x * MASK_WORDS;

    var rows: array<u32, 4>;
    var flags = 0u;
    for (var i = 0u; i < ROWS_PER_LANE; i++) {
        let index = base + i;
        if index < length {
            rows[i] = level_row(start + index);
            let word = atomicLoad(&tile_scratch[mask_base + ((index % ROWS_PER_TILE) >> 5u)]);
            if (word & (1u << (index & 31u))) != 0u {
                flags |= 1u << i;
            }
        }
    }

    let left_count = countOneBits(flags);
    lane_sums[0][lane] = left_count;
    workgroupBarrier();
    var src = 0u;
    for (var step = 1u; step < LANES; step *= 2u) {
        var value = lane_sums[src][lane];
        if lane >= step {
            value += lane_sums[src][lane - step];
        }
        src = 1u - src;
        lane_sums[src][lane] = value;
        workgroupBarrier();
    }

    var preceding = 0u;
    if lane > 0u {
        preceding = lane_sums[src][lane - 1u];
    }
    preceding += atomicLoad(&tile_scratch[group.x]);
    let dst = metadata.prefix[6] + start;
    var left = dst + preceding;
    var right = dst + arena[metadata.data[job + 5u]] + (base - preceding);
    for (var i = 0u; i < ROWS_PER_LANE; i++) {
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
