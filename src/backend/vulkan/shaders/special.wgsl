enable wgpu_f64;

// One group evaluates a feature on one node or on the entire symmetric
// frontier. Histogram generations are the resident trainer's original buffers.
alias Pair = vec4<u32>;
// The small-feature specialization has just one bin per lane.
const ITEMS = 4u;

struct Meta {
    head: array<u32, 8>,
    inv_scales: vec2<f64>,
    lambda_: f32,
    gamma: f32,
    mcw: f32,
    unused: u32,
    data: array<u32>,
}

struct Rules {
    alpha: f32,
    step: f32,
    threshold: u32,
    joint: u32,
    data: array<u32>,
}

struct Record {
    score: f64,
    feature: u32,
    split: u32,
    left: Pair,
    cats: array<u32, 8>,
}

struct Parent {
    sum: Pair,
    bounds: vec2<f32>
}

@group(0) @binding(0) var<storage, read> params: Meta;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read_write> hist: array<Pair>;
@group(0) @binding(3) var<storage, read> previous: array<Pair>;
@group(0) @binding(4) var<storage, read_write> output: array<Record>;
@group(0) @binding(5) var<storage, read> rules: Rules;

fn parent(node: u32) -> Parent {
    let i = node * 8u + 4u;
    let j = params.head[1] + node * 2u;
    return Parent(
        Pair(params.data[i], params.data[i + 1u], params.data[i + 2u], params.data[i + 3u]),
        bitcast<vec2<f32>>(vec2(rules.data[j], rules.data[j + 1u]))
    );
}

fn enabled(node: u32, f: u32) -> bool {
    let n = params.head[1];
    let at = n + params.head[4] * 2u + node * ((n + 31u) / 32u);
    return (rules.data[at + f / 32u] & (1u << (f % 32u))) != 0u;
}

fn plus(a: Pair, b: Pair) -> Pair {
    let g = a.x + b.x;
    let h = a.z + b.z;
    return Pair(g, a.y + b.y + u32(g < a.x), h, a.w + b.w + u32(h < a.z));
}

fn minus(a: Pair, b: Pair) -> Pair {
    return Pair(a.x - b.x, a.y - b.y - u32(a.x < b.x), a.z - b.z, a.w - b.w - u32(a.z < b.z));
}

fn real(p: Pair) -> vec2<f64> {
    let hi = vec2<f64>(bitcast<vec2<i32>>(p.yw));
    return (hi * 4294967296.0 + vec2<f64>(p.xz)) * params.inv_scales;
}

fn weight(p: vec2<f64>) -> f32 {
    if p.y <= 0.0 {
        return 0.0;
    }
    let l = f64(rules.alpha);
    let g = select(min(0.0, p.x + l), max(0.0, p.x - l), p.x > 0.0);
    var w = -g / (p.y + f64(params.lambda_));
    if rules.step != 0.0 {
        w = clamp(w, -f64(rules.step), f64(rules.step));
    }
    return f32(w);
}

fn gain(p: vec2<f64>, w: f32) -> f32 {
    if p.y <= 0.0 {
        return 0.0;
    }
    let v = 2.0 * p.x * f64(w) + (p.y + f64(params.lambda_)) * f64(w * w);
    return f32(-(v + 2.0 * f64(rules.alpha) * f64(abs(w))));
}

fn improve(parent: Parent, l: Pair, r: Pair, direction: i32) -> f64 {
    let a = real(l);
    let b = real(r);
    let h = min(a.y, b.y);
    if h <= 0.0 || h < f64(params.mcw) {
        return -1e100;
    }
    let vl = clamp(weight(a), parent.bounds.x, parent.bounds.y);
    let vr = clamp(weight(b), parent.bounds.x, parent.bounds.y);
    if (direction > 0 && vl > vr) || (direction < 0 && vl < vr) {
        return -1e100;
    }
    let p = real(parent.sum);
    let vp = clamp(weight(p), parent.bounds.x, parent.bounds.y);
    let diff = (gain(a, vl) + gain(b, vr)) - gain(p, vp);
    return f64(f32(f64(diff) - f64(params.gamma)));
}

// Only the smaller sibling has been scanned. Materialize each other bin
// once, before any group reads pooled category statistics.
@compute @workgroup_size(64)
fn subtract(@builtin(global_invocation_id) id: vec3<u32>) {
    let bins = params.head[2];
    let p = params.data[id.y * 8u + 2u];
    if id.x < bins && p != 0xffffffffu {
        let sibling = params.data[id.y * 8u + 3u];
        hist[id.y * bins + id.x] = minus(previous[p * bins + id.x], hist[sibling * bins + id.x]);
    }
}

var<workgroup> weights: array<f32, 256>;
var<workgroup> order: array<u32, 256>;
var<workgroup> scan: array<Pair, 64>;
var<workgroup> scores: array<f64, 64>;
var<workgroup> keys: array<u32, 64>;

fn reduce_sum(lane: u32, part: Pair) -> Pair {
    scan[lane] = part;
    workgroupBarrier();
    for (var d = 1u; d < 64u; d *= 2u) {
        var x = Pair(0u);
        if lane >= d {
            x = scan[lane - d];
        }
        workgroupBarrier();
        scan[lane] = plus(scan[lane], x);
        workgroupBarrier();
    }
    return scan[63];
}

var<workgroup> length: u32;

// A long numeric feature keeps inclusive prefixes in both generations.
// Parent subtraction is linear, so only freshly scanned nodes need this pass.
@compute @workgroup_size(64)
fn wide_prefix(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32
) {
    let lo = offsets[group.x];
    if lane == 0u {
        length = select(
            0u,
            offsets[group.x + 1u] - lo,
            params.data[group.y * 8u + 2u] == 0xffffffffu
        );
    }
    let n = workgroupUniformLoad(&length);
    if n <= 256u {
        return;
    }
    let start = group.y * params.head[2] + lo;
    var carry = Pair(0u);
    for (var base = 0u; base < n; base += 64u) {
        let j = base + lane;
        var x = Pair(0u);
        if j < n {
            x = hist[start + j];
        }
        let total = reduce_sum(lane, x);
        if j < n {
            hist[start + j] = plus(carry, scan[lane]);
        }
        carry = plus(carry, total);
        workgroupBarrier();
    }
}

@compute @workgroup_size(64)
fn evaluate(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
    @builtin(num_workgroups) grid: vec3<u32>
) {
    if lane == 0u {
        length = params.head[1];
    }
    let features = workgroupUniformLoad(&length);
    let index = params.head[4] + group.y * grid.x + group.x;
    var record: Record;
    record.feature = 0xffffffffu;

    for (var f = group.x; f < features; f += grid.x) {
        let lo = offsets[f];
        if lane == 0u {
            length = offsets[f + 1u] - lo;
        }
        let n = workgroupUniformLoad(&length);
        let attr = rules.data[f];
        let kind = attr & 3u;
        let dir = bitcast<i32>(attr) >> 2u;
        let joint = rules.joint != 0u;
        let count = select(1u, params.head[4], joint);

        var allowed = true;
        for (var i = 0u; i < count; i++) {
            allowed = allowed && enabled(group.y + i, f);
        }

        var best = f64(1e-6f) * f64(count);
        var key = 0xffffffffu;
        if ITEMS > 1u && n > 256u {
            if allowed {
                for (var j = lane; j < n; j += 64u) {
                    var forward_score: f64 = 0.0;
                    var reverse_score: f64 = 0.0;
                    for (var i = 0u; i < count; i++) {
                        let node = group.y + i;
                        let p = parent(node);
                        let base = node * params.head[2] + lo;
                        let left = hist[base + j];
                        var tail = hist[base + n - 1u];
                        if j != 0u {
                            tail = minus(tail, hist[base + j - 1u]);
                        }
                        forward_score += improve(p, left, minus(p.sum, left), dir);
                        reverse_score += improve(p, minus(p.sum, tail), tail, dir);
                    }

                    let back = 2u * n - 1u - j;
                    if (!joint || forward_score < 1e100)
                        && (forward_score > best
                            || (forward_score == best && key != 0xffffffffu && j < key)) {
                        best = forward_score;
                        key = j;
                    }
                    if (!joint || reverse_score < 1e100)
                        && (reverse_score > best
                            || (reverse_score == best && key != 0xffffffffu && back < key)) {
                        best = reverse_score;
                        key = back;
                    }
                }
            }
        } else {
            // Rank equal-weight categories by their original id, including signed zeros.
            for (var j = lane; j < n; j += 64u) {
                var sum = Pair(0u);
                if kind == 2u && allowed {
                    for (var i = 0u; i < count; i++) {
                        sum = plus(sum, hist[(group.y + i) * params.head[2] + lo + j]);
                    }
                }
                weights[j] = weight(real(sum));
            }
            workgroupBarrier();
            for (var j = lane; j < n; j += 64u) {
                var rank = j;
                if kind == 2u && allowed {
                    rank = 0u;
                    for (var k = 0u; k < n; k++) {
                        rank += u32(
                            weights[k] < weights[j] || (weights[k] == weights[j] && k < j)
                        );
                    }
                }
                order[rank] = j;
            }
            workgroupBarrier();

            var forward = array<f64, ITEMS>();
            var reverse = array<f64, ITEMS>();
            for (var i = 0u; i < count; i++) {
                let node = group.y + i;
                let p = parent(node);
                var part = Pair(0u);
                var values = array<Pair, ITEMS>();
                for (var k = 0u; k < ITEMS; k++) {
                    let j = lane * ITEMS + k;
                    if j < n && allowed {
                        values[k] = hist[node * params.head[2] + lo + order[j]];
                    }
                    part = plus(part, values[k]);
                }
                let total = reduce_sum(lane, part);
                var prefix = minus(scan[lane], part);
                for (var k = 0u; k < ITEMS; k++) {
                    let j = lane * ITEMS + k;
                    let bin = values[k];
                    let tail = minus(total, prefix);
                    prefix = plus(prefix, bin);
                    if j < n && allowed {
                        if kind == 1u {
                            let other = minus(total, bin);
                            forward[k] += improve(p, minus(p.sum, bin), bin, dir);
                            reverse[k] += improve(p, other, minus(p.sum, other), dir);
                        } else if kind == 2u {
                            let limit = min(n, rules.threshold);
                            if j + 1u < limit {
                                forward[k] += improve(p, minus(p.sum, prefix), prefix, dir);
                            }
                            if n - j < limit {
                                reverse[k] += improve(p, tail, minus(p.sum, tail), dir);
                            }
                        } else {
                            forward[k] += improve(p, prefix, minus(p.sum, prefix), dir);
                            reverse[k] += improve(p, minus(p.sum, tail), tail, dir);
                        }
                    }
                }
                workgroupBarrier();
            }

            // Encode CPU enumeration order, including interleaved one-hot directions.
            for (var k = 0u; k < ITEMS; k++) {
                let j = lane * ITEMS + k;
                let a = select(j, 2u * j, kind == 1u);
                let b = select(2u * n - 1u - j, 2u * j + 1u, kind == 1u);
                // Joint gains must be finite, even for finite inputs whose child
                // gains overflow f32. Preserve independent strict-greater behavior.
                if joint && !(forward[k] < 1e100) {
                    forward[k] = 0.0;
                }
                if joint && !(reverse[k] < 1e100) {
                    reverse[k] = 0.0;
                }
                if forward[k] > best || (forward[k] == best && key != 0xffffffffu && a < key) {
                    best = forward[k];
                    key = a;
                }
                if reverse[k] > best || (reverse[k] == best && key != 0xffffffffu && b < key) {
                    best = reverse[k];
                    key = b;
                }
            }
        }

        scores[lane] = best;
        keys[lane] = key;
        workgroupBarrier();
        for (var d = 32u; d > 0u; d /= 2u) {
            if lane < d {
                let t = lane + d;
                if scores[t] > scores[lane]
                    || (scores[t] == scores[lane] && keys[t] < keys[lane]) {
                    scores[lane] = scores[t];
                    keys[lane] = keys[t];
                }
            }
            workgroupBarrier();
        }

        if lane == 0u {
            let win = keys[0];
            var rec: Record;
            rec.feature = 0xffffffffu;
            if win != 0xffffffffu {
                rec.feature = f;
                rec.score = scores[0];
                let backward = select(win >= n, (win & 1u) != 0u, kind == 1u);
                let cut = select(win + 1u, 2u * n - 1u - win, backward);
                let missing = select(backward, !backward, kind != 0u);
                rec.split = select(cut, 0u, kind != 0u) | (u32(missing) << 31u);
                if kind == 1u {
                    let cat = win / 2u;
                    rec.cats[cat / 32u] = 1u << (cat % 32u);
                } else if kind == 2u {
                    for (var j = 0u; j < cut; j++) {
                        let cat = order[j];
                        rec.cats[cat / 32u] |= 1u << (cat % 32u);
                    }
                }
            }
            if rec.score > record.score {
                record = rec;
            }
        }
        workgroupBarrier();
    }
    if lane == 0u {
        output[index] = record;
    }
}

// Each node reconstructs only the winning child sum. Symmetric nodes
// share the cut and category mask, but keep individual (possibly negative) gains.
@compute @workgroup_size(64)
fn finish(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32
) {
    let node = group.x;
    let groups = min(params.head[1], 512u);
    let start = params.head[4] + select(node, 0u, rules.joint != 0u) * groups;
    var best: f64 = 0.0;
    var feature = 0xffffffffu;
    for (var f = lane; f < groups; f += 64u) {
        let s = output[start + f].score;
        let id = output[start + f].feature;
        if s > best || (s == best && id < feature) {
            best = s;
            feature = id;
        }
    }

    scores[lane] = best;
    keys[lane] = feature;
    workgroupBarrier();
    for (var d = 32u; d > 0u; d /= 2u) {
        if lane < d {
            let t = lane + d;
            if scores[t] > scores[lane]
                || (scores[t] == scores[lane] && keys[t] < keys[lane]) {
                scores[lane] = scores[t];
                keys[lane] = keys[t];
            }
        }
        workgroupBarrier();
    }

    let winner = workgroupUniformLoad(&keys[0]);
    if winner == 0xffffffffu {
        if lane == 0u {
            output[node].feature = winner;
        }
        return;
    }

    var rec = output[start + winner % groups];
    let attr = rules.data[winner];
    let cat = (attr & 3u) != 0u;
    let missing = (rec.split >> 31u) != 0u;
    let lo = offsets[winner];
    var sum = Pair(0u);
    let n = offsets[winner + 1u] - lo;
    if ITEMS > 1u && n > 256u {
        if lane == 0u {
            let base = node * params.head[2] + lo;
            let at = rec.split & 0x7fffffffu;
            if at > 0u {
                sum = hist[base + at - 1u];
            }
            if missing {
                sum = minus(hist[base + n - 1u], sum);
            }
        }
    } else {
        for (var j = lane; j < n; j += 64u) {
            let right = select(
                j >= (rec.split & 0x7fffffffu),
                (rec.cats[j / 32u] & (1u << (j % 32u))) != 0u,
                cat
            );
            if right == missing {
                sum = plus(sum, hist[node * params.head[2] + lo + j]);
            }
        }
    }

    let part = reduce_sum(lane, sum);
    if lane == 0u {
        let p = parent(node);
        rec.left = select(part, minus(p.sum, part), missing);
        rec.score = improve(p, rec.left, minus(p.sum, rec.left), bitcast<i32>(attr) >> 2u);
        output[node] = rec;
    }
}
