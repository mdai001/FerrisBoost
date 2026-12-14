enable wgpu_f64;

alias Pair = vec4<u32>;
struct Metadata {
    prefix: array<u32, 8>,
    inv_grad: f64,
    inv_hess: f64,
    lambda_: f32,
    gamma: f32,
    min_child_weight: f32,
    reserved: u32,
    data: array<u32>,
}

@group(0) @binding(0) var<storage, read> bins: array<u32>;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> pairs: array<Pair>;
@group(0) @binding(3) var<storage, read> metadata: Metadata;
// @global
@group(0) @binding(7) var<storage, read_write> arena: array<u32>;

fn level_row(index: u32) -> u32 {
    let src = metadata.prefix[5];
    if src == 0u { return metadata.data[metadata.prefix[4] * 8u + index]; }
    return arena[src + index];
}

// Physical slots address packed columns. Histogram offsets stay in feature order.
struct Column {
    bin_base: u32,
    width: u32,
    hist_base: u32,
}

fn column_info(feature: u32, node_base: u32) -> Column {
    let feature_count = metadata.prefix[1];
    var slot = feature;
    if metadata.prefix[7] != 0u {
        slot = offsets[feature_count + 1u + feature];
    }
    let first = offsets[feature];
    let width = offsets[feature + 1u] - first;
    return Column(slot * metadata.prefix[0], width, (node_base + first) * 4u);
}

fn accumulate_wide(col: Column, row: u32, p: Pair) {
    if col.width == 0u { return; }
    let pos = col.bin_base + row;
    let bin = (bins[pos >> 1u] >> ((pos & 1u) * 16u)) & 65535u;
    if bin < col.width {
        let dst = col.hist_base + bin * 4u;
        add_global(dst, p.x, p.y);
        add_global(dst + 2u, p.z, p.w);
    }
}

// One 1024-row tile is divided into four independent 256-lane groups.
// Adjacent columns share one row and gradient read. Each split sum still
// targets the original feature offset, including a partial last group.
const COLUMNS = 16u;
const SLICES = 4u;
var<immediate> part: vec2<u32>;

@compute @workgroup_size(256)
fn level_hist_reuse(@builtin(workgroup_id) group: vec3<u32>,
                 @builtin(local_invocation_index) lane: u32) {
    hist_r4(group, lane, 0u, metadata.prefix[1]);
}

@compute @workgroup_size(256)
fn stripe_hist_r4(@builtin(workgroup_id) group: vec3<u32>,
                  @builtin(local_invocation_index) lane: u32) {
    let features = metadata.prefix[1];
    if part.y == 0u { return; }
    let begin = features * part.x / part.y;
    let end = features * (part.x + 1u) / part.y;
    if begin >= end { return; }
    hist_r4(group, lane, begin, end);
}

fn hist_r4(group: vec3<u32>, lane: u32, feature_begin: u32, feature_end: u32) {
    let total_bins = metadata.prefix[2];
    let node_count = metadata.prefix[4];
    var node = group.z;
    var tile = group.x;
    if metadata.reserved != 0u {
        // Host validates the span and dispatches exactly one group per entry.
        let encoded = metadata.data[metadata.reserved + group.x];
        node = encoded & 255u;
        tile = encoded >> 8u;
    }
    let feature = feature_begin + (group.y / SLICES) * COLUMNS;
    if node >= node_count || feature >= feature_end { return; }
    let node_word = node * 8u;
    let row_start = metadata.data[node_word];
    let scan_count = metadata.data[node_word + 1u];
    let parent = metadata.data[node_word + 2u];
    if parent != 0xffffffffu { return; }
    let start = tile * 1024u;
    if start >= scan_count { return; }
    let end = min(1024u, scan_count - start);
    let index = (group.y % SLICES) * 256u + lane;
    if index >= end { return; }

    let node_base = node * total_bins;
    let row = level_row(row_start + start + index);
    let p = pairs[row];
    if all(p == Pair(0u)) { return; }
    let last = min(feature_end, feature + COLUMNS);
    for (var f = feature; f < last; f++) {
        accumulate_wide(column_info(f, node_base), row, p);
    }
}
