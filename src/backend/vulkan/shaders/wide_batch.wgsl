// One column per shared tile. Reuse row indices and gradients across
// a stripe of columns without changing the physical column layout.
// @lanes
const PLANE_BINS = 1024u;
// @planes

fn update(sample: Sample, base: u32, width: u32) {
    let pos = base + sample.row;
    let bin = (bins[pos >> 1u] >> ((pos & 1u) * 16u)) & 65535u;
    if bin < width {
        let p = sample.value;
        add_partial(bin * 4u, p.x, p.y);
        add_partial(bin * 4u + 2u, p.z, p.w);
    }
}

@compute @workgroup_size(LANES)
fn wide_hist(@builtin(workgroup_id) group: vec3<u32>,
             @builtin(num_workgroups) grid: vec3<u32>,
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
    let start = tile * TILE_ROWS;
    if metadata.data[job + 2u] != 0xffffffffu || start >= count { return; }
    let length = min(count - start, TILE_ROWS);
    let row_start = metadata.data[job] + start;
    let features = metadata.prefix[1];
    let bins_per_node = metadata.prefix[2];
    let stride = metadata.prefix[0];

    // Only load the rows that exist. The same lane owns its samples
    // throughout the stripe, including the partial tile of each node.
    // @loads
    for (var f = group.y; f < features; f += grid.y) {
        let begin = offsets[f];
        let width = offsets[f + 1u] - begin;
        var slot = f;
        if metadata.prefix[7] != 0u { slot = offsets[features + 1u + f]; }
        let base = slot * stride;

        // All lanes finish the previous merge before any lane clears.
        workgroupBarrier();
        for (var j = lane; j < 4u * PLANE_BINS; j += LANES) {
            atomicStore(&partial[j], 0u);
        }
        workgroupBarrier();
        // @updates
        workgroupBarrier();
        for (var j = lane; j < width; j += LANES) {
            let dst = (node * bins_per_node + begin + j) * 4u;
            if count <= TILE_ROWS {
                store_partial(dst, j * 4u);
            } else {
                merge_partial(dst, j * 4u);
                merge_partial(dst + 2u, j * 4u + 2u);
            }
        }
    }
}
