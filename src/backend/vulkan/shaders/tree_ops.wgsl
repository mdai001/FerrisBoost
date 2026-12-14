struct Params {
    count: u32,
    bin_bytes: u32,
    cut: u32,
    missing_left: u32,
    cat_count: u32,
    column_size: u32,
}
@group(0) @binding(0) var<storage, read> params: Params;
@group(0) @binding(1) var<storage, read> first: array<u32>;
@group(0) @binding(2) var<storage, read> second: array<u32>;
@group(0) @binding(3) var<storage, read> categories: array<u32>;
@group(0) @binding(4) var<storage, read_write> result: array<u32>;

@compute @workgroup_size(64)
fn subtract(@builtin(global_invocation_id) id: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>) {
    let bin = id.x + id.y * grid.x * 64u;
    if bin >= params.count { return; }
    // Each gradient and Hessian is one little-endian two-word integer.
    for (var i = bin * 4u; i < bin * 4u + 4u; i += 2u) {
        let borrow = u32(first[i] < second[i]);
        result[i] = first[i] - second[i];
        result[i + 1u] = first[i + 1u] - second[i + 1u] - borrow;
    }
}

fn goes_left(row: u32) -> bool {
    let per_word = 4u / params.bin_bytes;
    let bits = 8u * params.bin_bytes;
    let mask = (1u << bits) - 1u;
    let bin = (first[row / per_word] >> ((row % per_word) * bits)) & mask;
    if bin == mask { return params.missing_left != 0u; }
    if params.cat_count == 0u { return bin < params.cut; }
    let word = bin / 32u;
    if word >= params.cat_count { return true; }
    return (categories[word] & (1u << (bin % 32u))) == 0u;
}

var<workgroup> row_scan: array<u32, 128>;
var<workgroup> invalid_row: atomic<u32>;

@compute @workgroup_size(128)
fn partition_rows(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lane = local_id.x;
    if lane == 0u {
        atomicStore(&invalid_row, 0u);
    }
    workgroupBarrier();

    var left_before = 0u;
    var tile_base = 0u;
    loop {
        if tile_base >= params.count { break; }

        let index = tile_base + lane;
        let valid = index < params.count;
        var row = 0u;
        if valid {
            row = second[index];
        }
        if valid && row >= params.column_size {
            atomicOr(&invalid_row, 1u);
        }
        var is_left = false;
        if valid && row < params.column_size {
            is_left = goes_left(row);
        }
        row_scan[lane] = u32(is_left);
        workgroupBarrier();

        // Inclusive Hillis-Steele scan within this 128-row tile. The barrier
        // before each write keeps every lane reading the previous scan stage.
        var offset = 1u;
        loop {
            if offset >= 128u { break; }
            var addend = 0u;
            if lane >= offset {
                addend = row_scan[lane - offset];
            }
            workgroupBarrier();
            row_scan[lane] = row_scan[lane] + addend;
            workgroupBarrier();
            offset = offset * 2u;
        }

        let right_before = tile_base - left_before;
        if valid && row < params.column_size {
            if is_left {
                let left_rank = row_scan[lane] - 1u;
                result[1u + left_before + left_rank] = row;
            } else {
                let right_rank = lane - row_scan[lane];
                result[params.count - right_before - right_rank] = row;
            }
        }
        left_before = left_before + row_scan[127u];
        workgroupBarrier();
        tile_base = tile_base + 128u;
    }

    let right_count = params.count - left_before;
    // Right rows were placed from the end backwards; reverse them in parallel
    // to restore their original encounter order after all tile offsets are known.
    storageBarrier();
    for (var i = lane; i < right_count / 2u; i += 128u) {
        let left_index = left_before + 1u + i;
        let right_index = params.count - i;
        let tmp = result[left_index];
        result[left_index] = result[right_index];
        result[right_index] = tmp;
    }
    workgroupBarrier();

    if lane == 0u {
        if atomicLoad(&invalid_row) != 0u {
            result[0] = 0xffffffffu;
        } else {
            result[0] = left_before;
        }
    }
}
