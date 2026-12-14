// Feature-major U8 or U16 elements packed little-endian into storage words.
@group(0) @binding(0) var<storage, read> bins: array<u32>;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> pairs: array<vec4<u32>>;
struct Selection {
    dispatch: vec3<u32>,
    count: u32,
    row_count: u32,
    feature_count: u32,
    bin_bytes: u32,
    rows: array<u32>,
}
@group(0) @binding(3) var<storage, read> selection: Selection;
// @global

// @partial
var<workgroup> dimensions: vec3<u32>;

// @merge

@compute @workgroup_size(64)
fn train_hist(@builtin(workgroup_id) group: vec3<u32>,
              @builtin(local_invocation_index) lane: u32,
              @builtin(num_workgroups) grid: vec3<u32>) {
    // Uniform bounds keep every lane at the same barriers on oversized grids.
    if lane == 0u {
        dimensions = vec3<u32>(selection.count, selection.feature_count, selection.bin_bytes);
    }
    let dims = workgroupUniformLoad(&dimensions);
    for (var f = group.y; f < dims.y; f += grid.y) {
        let base = offsets[f];
        let width = offsets[f + 1u] - base;
        if dims.z == 2u {
            for (var start = group.x * 1024u; start < dims.x; start += grid.x * 1024u) {
                let end = min(start + 1024u, dims.x);
                for (var i = start + lane; i < end; i += 64u) {
                    let row = selection.rows[i];
                    let pos = f * selection.row_count + row;
                    let bin = (bins[pos / 2u] >> ((pos % 2u) * 16u)) & 65535u;
                    if bin < width {
                        let dst = (base + bin) * 4u;
                        let pair = pairs[row];
                        add_global(dst, pair.x, pair.y);
                        add_global(dst + 2u, pair.z, pair.w);
                    }
                }
            }
            continue;
        }
        for (var start = group.x * 1024u; start < dims.x; start += grid.x * 1024u) {
            clear_partial(lane, width);
            workgroupBarrier();
            let end = min(start + 1024u, dims.x);
            for (var i = start + lane; i < end; i += 64u) {
                let row = selection.rows[i];
                let pos = f * selection.row_count + row;
                let bin = (bins[pos / 4u] >> ((pos % 4u) * 8u)) & 255u;
                if bin < width {
                    let pair = pairs[row];
                    add_partial(bin * 4u, pair.x, pair.y);
                    add_partial(bin * 4u + 2u, pair.z, pair.w);
                }
            }
            workgroupBarrier();
            for (var bin = lane; bin < width; bin += 64u) {
                let dst = (base + bin) * 4u;
                merge_partial(dst, bin * 4u);
                merge_partial(dst + 2u, bin * 4u + 2u);
            }
            workgroupBarrier();
        }
    }
}
