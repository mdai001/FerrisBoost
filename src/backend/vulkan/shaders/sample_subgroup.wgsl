// Uniform sampling before exact quantization. Params contain the threshold
// and precombined tree key (low word first), row count and arena offset.
// The offset is reserved for the later root scatter.
@group(0) @binding(0) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> params: array<u32>;
@group(0) @binding(2) var<storage, read_write> fixed_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> summaries: array<u32>;

fn join_words(low: u32, high: u32) -> u64 {
    return (u64(high) << 32u) | u64(low);
}

// Match src/data/subsample.rs. The host supplies seed XOR
// rotate_left(tree * 0x9e3779b97f4a7c15, 23). All products wrap modulo 2^64.
fn row_selected(row: u32) -> bool {
    let threshold = join_words(params[0], params[1]);
    let key = join_words(params[2], params[3]);
    var z = key ^ (u64(row) * join_words(0x6659fd93u, 0xd6e8feb8u));
    z = (z ^ (z >> 30u)) * join_words(0x1ce4e5b9u, 0xbf58476du);
    z = (z ^ (z >> 27u)) * join_words(0x133111ebu, 0x94d049bbu);
    z ^= z >> 31u;
    // The all-ones threshold accepts every 53-bit draw.
    return (z >> 11u) < threshold;
}

var<workgroup> partial: array<vec3<u32>, 128>;

@compute @workgroup_size(128)
fn sample_pairs(@builtin(workgroup_id) group: vec3<u32>,
                @builtin(local_invocation_index) lane: u32,
                @builtin(num_workgroups) grid: vec3<u32>,
                @builtin(subgroup_id) subgroup: u32,
                @builtin(subgroup_invocation_id) sl: u32,
                @builtin(num_subgroups) subgroup_count: u32) {
    // Uniformly discard padded groups before row/summary accesses or barriers.
    let row_count = params[4];
    let logical_groups = max(1u, row_count / 128u + u32(row_count % 128u != 0u));
    let logical_group = group.x + group.y * grid.x;
    if logical_group >= logical_groups {
        return;
    }
    let row = logical_group * 128u + lane;
    var bits = vec2<u32>(0u);
    var kept = 0u;
    if row < params[4] {
        kept = u32(row_selected(row));
        // Preserve selected bit patterns, including signed zero and NaN payloads.
        bits = pairs[row] & vec2<u32>(0u - kept);
        fixed_words[4u * row] = bits.x;
        fixed_words[4u * row + 1u] = bits.y;
    }

    // Signless binary32 words sort by magnitude. Padding contributes zeros,
    // and a selected zero pair still contributes one to the sample count.
    let high_g = subgroupMax(bits.x & 0x7fffffffu);
    let high_h = subgroupMax(bits.y & 0x7fffffffu);
    let selected = subgroupAdd(kept);
    if sl == 0u {
        partial[subgroup] = vec3<u32>(high_g, high_h, selected);
    }
    workgroupBarrier();
    if lane == 0u {
        var total = vec3<u32>(0u);
        for (var s = 0u; s < subgroup_count; s++) {
            let part = partial[s];
            total = vec3<u32>(max(total.xy, part.xy), total.z + part.z);
        }
        let base = logical_group * 8u;
        summaries[base] = total.x;
        summaries[base + 1u] = total.y;
        summaries[base + 2u] = total.z;
    }
}
