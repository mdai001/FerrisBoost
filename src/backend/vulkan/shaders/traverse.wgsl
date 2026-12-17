@group(0) @binding(0) var<storage, read> bins0: array<u32>;
@group(0) @binding(1) var<storage, read> bins1: array<u32>;
@group(0) @binding(2) var<storage, read> metadata: array<u32>;
@group(0) @binding(3) var<storage, read_write> delta: array<u32>;

@compute @workgroup_size(128)
fn traverse(@builtin(workgroup_id) group: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
            @builtin(num_workgroups) grid: vec3<u32>) {
    let nrows = metadata[0];
    let logical_groups = nrows / 128u + u32(nrows % 128u != 0u);
    let logical_group = group.x + group.y * grid.x;
    // Uniformly discard padded groups before row/tree/bin reads or writes.
    if logical_group >= logical_groups {
        return;
    }
    let row = logical_group * 128u + lane;
    if row >= nrows {
        return;
    }

    let node_count = metadata[3];
    var node = 0u;
    for (var step = 0u; step < node_count; step++) {
        if node >= node_count {
            return;
        }
        let base = 4u + 6u * node;
        let block_id = metadata[base];
        let slot = metadata[base + 1u];
        if block_id == 0xffffffffu {
            delta[row] = slot;
            return;
        }

        let pos = slot * nrows + row;
        let wide = metadata[1u + block_id] == 2u;
        let word_index = pos >> select(2u, 1u, wide);
        var word: u32;
        if block_id == 0u {
            word = bins0[word_index];
        } else {
            word = bins1[word_index];
        }
        let shift = select((pos & 3u) * 8u, (pos & 1u) * 16u, wide);
        let missing = select(255u, 65535u, wide);
        let bin = (word >> shift) & missing;
        // @category_route
        let cut = metadata[base + 2u];
        let route = metadata[base + 3u];
        var left = select(bin < cut, (route & 1u) != 0u, bin == missing);
        if (route & 2u) != 0u && bin != missing {
            let at = 4u + node_count * 6u + cut + bin / 32u;
            left = (metadata[at] & (1u << (bin % 32u))) == 0u;
        }
        // @route_end
        node = metadata[base + select(5u, 4u, left)];
    }
}
