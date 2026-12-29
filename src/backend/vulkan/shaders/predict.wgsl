struct Params {
    rows: u32,
    features: u32,
    outputs: u32,
    trees: u32,
    tree_offset: u32,
    cat_offset: u32,
    base_bits: u32,
    uniform_base: u32,
}

@group(0) @binding(0) var<storage, read> model: array<u32>;
@group(0) @binding(1) var<storage, read> matrix: array<u32>;
@group(0) @binding(2) var<storage, read_write> margins: array<f32>;
@group(0) @binding(3) var<storage, read> params: Params;

@compute @workgroup_size(64)
fn predict(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.x;
    if row >= params.rows { return; }
    // Keep tree addition order. A uniform intercept needs no per-row read.
    let scalar = params.outputs == 1u;
    var margin = 0.0;
    if scalar {
        if params.uniform_base != 0u {
            margin = bitcast<f32>(params.base_bits);
        } else {
            margin = margins[row];
        }
    }
    for (var t = 0u; t < params.trees; t++) {
        let tree = params.tree_offset + 2u * t;
        var node = model[tree] * 8u;
        loop {
            let flags = model[node + 4u];
            if (flags & 1u) != 0u {
                let weight = bitcast<f32>(model[node + 5u]);
                if scalar {
                    margin = margin + weight;
                } else {
                    let out = row * params.outputs + model[tree + 1u];
                    margins[out] = margins[out] + weight;
                }
                break;
            }
            let bits = matrix[row * params.features + model[node]];
            var left = (flags & 2u) != 0u;
            if (bits & 0x7fffffffu) <= 0x7f800000u {
                let value = bitcast<f32>(bits);
                if (flags & 4u) != 0u {
                    left = true;
                    if value >= 0.0 && value < 16777216.0 {
                        let code = u32(value);
                        let word = code >> 5u;
                        if word < model[node + 7u] {
                            let mask = model[params.cat_offset + model[node + 6u] + word];
                            left = ((mask >> (code & 31u)) & 1u) == 0u;
                        }
                    }
                } else {
                    left = value < bitcast<f32>(model[node + 1u]);
                }
            }
            node = 8u * model[node + select(3u, 2u, left)];
        }
    }
    if scalar { margins[row] = margin; }
}
