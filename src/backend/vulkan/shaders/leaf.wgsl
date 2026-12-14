struct LeafRecord {
    offset: u32,
    len: u32,
    value: f32,
    padding: u32,
};

@group(0) @binding(0) var<storage, read> rows: array<u32>;
@group(0) @binding(1) var<storage, read_write> prediction_delta: array<f32>;
@group(0) @binding(2) var<storage, read> leaves: array<LeafRecord>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let leaf = leaves[workgroup.y];
    let index = workgroup.x * 256u + local.x;
    if (index < leaf.len) {
        let row = rows[leaf.offset + index];
        prediction_delta[row] = leaf.value;
    }
}
