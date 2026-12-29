// A workgroup fetches four rows per lane once and shares their
// fixed pairs across several tiles of adjacent byte-sized columns.
// @columns
const PLANE_BINS = COLUMNS * 255u;
// @planes

fn update(row: u32, pair: Pair, base: u32, column: u32) {
    // Skip padded lanes before loading row zero or contending on its bins.
    // @skip_zero
    let pos = base + row;
    let code = (bins[pos >> 2u] >> ((pos & 3u) * 8u)) & 255u;
    if code != 255u {
        let index = (column * 255u + code) * 4u;
        add_partial(index, pair.x, pair.y);
        add_partial(index + 2u, pair.z, pair.w);
    }
}

@compute @workgroup_size($lanes)
fn narrow_hist(@builtin(workgroup_id) group: vec3<u32>,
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
    let start = tile * ${tile}u;
    if metadata.data[job + 2u] != 0xffffffffu || start >= count { return; }
    let length = min(count - start, ${tile}u);
    let row_start = metadata.data[job] + start;
    let features = metadata.prefix[1];
    let bins_per_node = metadata.prefix[2];
    let hist_slot = select(node, node / 2u, metadata.prefix[7] == 3u);
    let stride = metadata.prefix[0];
    let a = load_sample(row_start, lane, length);
    let b = load_sample(row_start, lane + ${lanes}u, length);
    let c = load_sample(row_start, lane + ${two}u, length);
    let d = load_sample(row_start, lane + ${three}u, length);
    for (var first = group.y * COLUMNS; first < features; first += grid.y * COLUMNS) {
        // All lanes finish reading the previous tile before it is reused.
        workgroupBarrier();
        // @clear_begin
        for (var j = lane; j < 4u * PLANE_BINS; j += ${lanes}u) {
            atomicStore(&partial[j], 0u);
        }
        workgroupBarrier();
        let n = min(COLUMNS, features - first);
        // @clear_end
        for (var k = 0u; k < n; k++) {
            var slot = first + k;
            if metadata.prefix[7] != 0u { slot = offsets[features + 1u + slot]; }
            let base = slot * stride;
            update(a.row, a.value, base, k);
            update(b.row, b.value, base, k);
            update(c.row, c.value, base, k);
            update(d.row, d.value, base, k);
        }
        workgroupBarrier();
        // @flush_begin
        for (var k = 0u; k < n; k++) {
            let feature = first + k;
            let begin = offsets[feature];
            if lane < offsets[feature + 1u] - begin {
                let dst = (hist_slot * bins_per_node + begin + lane) * 4u;
                let local = (k * 255u + lane) * 4u;
                if count <= ${tile}u {
                    store_partial(dst, local);
                } else {
                    merge_partial(dst, local);
                    merge_partial(dst + 2u, local + 2u);
                }
            }
        }
        // @flush_end
    }
}
