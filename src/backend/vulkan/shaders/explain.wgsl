// One lane owns a (row, output group) pair. Walk both branches in reference
// order, including the unsatisfied branch. No atomics or workgroup reductions.
// Model: eight quadrature nodes, eight weights, features, groups, tree count,
// then (root, unique-feature list, list length) per tree. All addresses are words.
// Batch: pairs, scratch stride, output stride, margin flag, group means, biases
// (per pair with margins, otherwise per group), then the row-major input.
@group(0) @binding(0) var<storage, read> model: array<u32>;
@group(0) @binding(1) var<storage, read> batch: array<u32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(0) @binding(3) var<storage, read_write> work: array<u32>;

fn value(at: u32) -> f32 { return bitcast<f32>(model[at]); }
fn load_f(at: u32) -> f32 { return bitcast<f32>(work[at]); }
fn save_f(at: u32, v: f32) { work[at] = bitcast<u32>(v); }

fn goes_left(n: u32, row: u32) -> bool {
    let bits = batch[row + model[n]];
    let flags = model[n + 4u];
    if (bits & 0x7fffffffu) > 0x7f800000u { return (flags & 2u) != 0u; }
    let x = bitcast<f32>(bits);
    if (flags & 4u) == 0u { return x < value(n + 1u); }
    if x < 0.0 || x >= 16777216.0 { return true; }
    let code = u32(x);
    let word = code >> 5u;
    if word >= model[n + 7u] { return true; }
    return ((model[model[n + 6u] + word] >> (code & 31u)) & 1u) == 0u;
}

// Frames hold C[8], H[8], edge probability, split feature and a shadow flag.
// Level zero represents an unseen split with probability one. A repeated
// split temporarily shadows its nearest earlier occurrence for interactions.
const FRAME: u32 = 19u;
fn factor(a: f32, i: u32) -> f32 {
    return 1.0 + a * value(i);
}

fn descend(n: u32, child: u32, row: u32, stack: u32, frame: u32) {
    let prev = stack + FRAME * model[n + 10u];
    let old = load_f(prev + 16u);
    let next = frame + FRAME;
    var prob = 0.0;
    if goes_left(n, row) == (child == model[n + 2u]) {
        prob = old / value(child + 8u);
    }
    save_f(next + 16u, prob);
    work[next + 17u] = model[n];
    work[next + 18u] = 0u;
    work[prev + 18u] = 1u;
    for (var i = 0u; i < 8u; i++) {
        var c = load_f(frame + i) * factor(prob - 1.0, i);
        if old != 1.0 { c = c / factor(old - 1.0, i); }
        save_f(next + i, c);
    }
}

fn delta(h: u32, a: f32, b: f32) -> f32 {
    var acc = 0.0;
    if a != 0.0 {
        for (var i = 0u; i < 8u; i++) {
            acc += a * load_f(h + i) / factor(a, i);
        }
    }
    if b != 0.0 {
        for (var i = 0u; i < 8u; i++) {
            acc -= b * load_f(h + i) / factor(b, i);
        }
    }
    return acc;
}

fn interaction(h: u32, a: f32, b: f32, q: f32) -> f32 {
    var acc = 0.0;
    if q == 0.0 { return acc; }
    for (var i = 0u; i < 8u; i++) {
        var edge = a / factor(a, i);
        if b != 0.0 { edge -= b / factor(b, i); }
        acc += q * load_f(h + i) * edge / factor(q, i);
    }
    return acc;
}

fn walk(root: u32, row: u32, slots: u32, stack: u32, dst: u32, matrix: bool) {
    if (model[root + 4u] & 1u) != 0u { return; }
    let nc = model[16u] + 1u;
    for (var i = 0u; i < 8u; i++) { save_f(stack + i, 1.0); }
    save_f(stack + 16u, 1.0);
    var frame = stack;
    var n = root;
    loop {
        if (model[n + 4u] & 1u) == 0u {
            let child = model[n + 2u];
            descend(n, child, row, stack, frame);
            n = child;
            frame += FRAME;
            continue;
        }
        let scale = value(n + 5u);
        for (var i = 0u; i < 8u; i++) {
            save_f(frame + 8u + i, load_f(frame + i) * scale * value(8u + i));
        }
        // Return from the completed subtree. Left results stay in the parent
        // while its right subtree reuses the same child frames.
        loop {
            if n == root { return; }
            let parent = model[n + 9u];
            let prev = stack + FRAME * model[parent + 10u];
            let h = frame + 8u;
            let a = load_f(frame + 16u) - 1.0;
            let b = load_f(prev + 16u) - 1.0;
            let d = delta(h, a, b);
            if matrix {
                let f = model[parent];
                let line = dst + f * nc;
                result[line + f] += d;
                var j = frame - FRAME;
                while j > stack {
                    if work[j + 18u] == 0u {
                        let col = work[j + 17u];
                        result[line + col] += interaction(h, a, b, load_f(j + 16u) - 1.0);
                    }
                    j -= FRAME;
                }
            } else {
                let slot = slots + model[parent + 11u];
                save_f(slot, load_f(slot) + d);
            }
            work[prev + 18u] = 0u;
            frame -= FRAME;
            let right = model[parent + 3u];
            for (var i = 0u; i < 8u; i++) {
                let at = frame + 8u + i;
                var v = load_f(h + i);
                if n == right { v = load_f(at) + v; }
                save_f(at, v);
            }
            if n != right {
                descend(parent, right, row, stack, frame);
                frame += FRAME;
                n = right;
                break;
            }
            n = parent;
        }
    }
}

fn saabas(root: u32, row: u32, slots: u32) {
    var n = root;
    while (model[n + 4u] & 1u) == 0u {
        let child = model[n + select(3u, 2u, goes_left(n, row))];
        let slot = slots + model[n + 11u];
        save_f(slot, load_f(slot) + (value(child + 5u) - value(n + 5u)));
        n = child;
    }
}

fn explain_pair(pair: u32, approx: bool, matrix: bool) {
    if pair >= batch[0] { return; }
    let groups = model[17u];
    let g = pair % groups;
    let has_margin = batch[3] != 0u;
    let bias_at = 4u + groups + select(g, pair, has_margin);
    let row = 4u + groups + select(groups, batch[0], has_margin)
        + (pair / groups) * model[16u];
    let dst = pair * batch[2];
    let slots = pair * batch[1];
    var bias = 0.0;
    if !approx { bias = bitcast<f32>(batch[4u + g]); }
    for (var t = g; t < model[18u]; t += groups) {
        let tree = 19u + t * 3u;
        let root = model[tree];
        let list = model[tree + 1u];
        let count = model[tree + 2u];
        if !matrix {
            for (var s = 0u; s < count; s++) { save_f(slots + s, 0.0); }
        }
        if approx {
            bias += value(root + 5u);
            saabas(root, row, slots);
        } else {
            walk(root, row, slots, slots + count, dst, matrix);
        }
        if !matrix {
            for (var s = 0u; s < count; s++) {
                result[dst + model[list + s]] += load_f(slots + s);
            }
        }
    }
    result[dst + batch[2] - 1u] = bias + bitcast<f32>(batch[bias_at]);
}

@compute @workgroup_size(64)
fn clear_output(@builtin(global_invocation_id) id: vec3<u32>,
                @builtin(num_workgroups) grid: vec3<u32>) {
    for (var i = id.x; i < batch[0] * batch[2]; i += grid.x * 64u) {
        result[i] = 0.0;
    }
}

@compute @workgroup_size(64)
fn contributions(@builtin(global_invocation_id) id: vec3<u32>) {
    explain_pair(id.x, false, false);
}

@compute @workgroup_size(64)
fn approximate(@builtin(global_invocation_id) id: vec3<u32>) {
    explain_pair(id.x, true, false);
}

@compute @workgroup_size(64)
fn interactions(@builtin(global_invocation_id) id: vec3<u32>) {
    explain_pair(id.x, false, true);
}

// Only the upper triangle writes. The next dispatch sees both halves after
// the storage barrier and subtracts partners in ascending feature order.
@compute @workgroup_size(64)
fn symmetrize(@builtin(global_invocation_id) id: vec3<u32>,
              @builtin(num_workgroups) grid: vec3<u32>) {
    let nc = model[16u] + 1u;
    for (var i = id.x; i < batch[0] * batch[2]; i += grid.x * 64u) {
        let r = (i / nc) % nc;
        let c = i % nc;
        if r < c {
            let j = i + (c - r) * (nc - 1u);
            let avg = 0.5 * (result[i] + result[j]);
            result[i] = avg;
            result[j] = avg;
        }
    }
}

@compute @workgroup_size(64)
fn diagonal(@builtin(global_invocation_id) id: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>) {
    let nc = model[16u] + 1u;
    for (var i = id.x; i < batch[0] * nc; i += grid.x * 64u) {
        let r = i % nc;
        let line = i * nc;
        var v = result[line + r];
        for (var c = 0u; c < nc; c++) {
            if c != r { v -= result[line + c]; }
        }
        result[line + r] = v;
    }
}
