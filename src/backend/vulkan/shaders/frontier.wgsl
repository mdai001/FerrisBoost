// One workgroup per column block. The host reserves disjoint space for
// descriptors, both children of each split and the compact tile list.
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@group(0) @binding(1) var<storage, read> rows: array<u32>;
var<workgroup> counts: array<u32, 64>;
var<workgroup> offsets: array<u32, 64>;

@group(0) @binding(2) var<storage, read_write> child_hist: array<vec4<u32>>;

@compute @workgroup_size(64)
fn prepare_frontier(@builtin(local_invocation_index) lane: u32) {
    prepare(lane);
}

@compute @workgroup_size(64)
fn prepare_narrow(@builtin(local_invocation_index) lane: u32) {
    // One lane owns each bin across every child. Only the destination
    // generation is bound. No reads of the concurrently updated node table.
    let bins = data[2];
    let nodes = 2u * data[arrayLength(&data) - 16u];
    if lane < bins {
        for (var node = 0u; node < nodes; node++) {
            child_hist[node * bins + lane] = vec4<u32>(0u);
        }
    }
    prepare(lane);
}

fn prepare(lane: u32) {
    let grid = arrayLength(&data) - 12u;
    let header = grid - 4u;
    let n = data[header];
    let tile_base = 16u * n;
    var small = 0u;
    if lane < n {
        let record = header - (n - lane) * 12u;
        let start = data[record];
        let len = data[record + 1u];
        let left = min(rows[lane], len);
        let right = len - left;
        // Preserve the tree's left/right order. Only the source of the
        // histogram changes. The left child wins a tie, as on the host.
        small = 2u * lane + select(0u, 1u, left > right);
        let scan = 16u + 8u * small;
        let derived = 16u + 8u * (small ^ 1u);
        data[scan] = start + select(0u, left, left > right);
        data[scan + 1u] = min(left, right);
        data[scan + 2u] = 0xffffffffu;
        data[scan + 3u] = 0xffffffffu;
        data[derived] = 0u;
        data[derived + 1u] = 0u;
        data[derived + 2u] = data[record + 2u];
        data[derived + 3u] = small;
        for (var k = 0u; k < 4u; k++) {
            data[20u + 16u * lane + k] = data[record + 4u + k];
            data[28u + 16u * lane + k] = data[record + 8u + k];
        }
        let tile_rows = data[record + 3u];
        let scan_rows = min(left, right);
        counts[lane] = scan_rows / tile_rows + u32(scan_rows % tile_rows != 0u);
    }
    workgroupBarrier();
    if lane == 0u {
        var tiles = 0u;
        for (var j = 0u; j < n; j++) {
            offsets[j] = tiles;
            tiles += counts[j];
        }
        let nodes = 2u * n;
        data[4] = nodes;
        data[5] = data[header + 1u];
        data[6] = 0u;
        data[7] = data[header + 2u];
        data[15] = select(0u, tile_base, tiles > 0u);
        data[grid] = (data[2] + 63u) / 64u;
        data[grid + 1u] = nodes;
        data[grid + 2u] = 1u;
        data[grid + 3u] = max(1u, tiles);
        data[grid + 4u] = data[header + 3u];
        data[grid + 5u] = select(nodes, 1u, tiles > 0u);
        data[grid + 6u] = min(data[1], 512u);
        data[grid + 7u] = nodes;
        data[grid + 8u] = 1u;
        data[grid + 9u] = nodes;
        data[grid + 10u] = 1u;
        data[grid + 11u] = 1u;
    }
    workgroupBarrier();
    if lane < n {
        for (var tile = 0u; tile < counts[lane]; tile++) {
            data[16u + tile_base + offsets[lane] + tile] = (tile << 8u) | small;
        }
    }
}
