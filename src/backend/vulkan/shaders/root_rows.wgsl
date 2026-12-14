// Quantize -> reduce_root (one group) -> scatter_rows (one group per 128 rows).
// Insert a compute write-to-read barrier between dispatches. The row region
// starts at params[5] in words and must be disjoint from arena[0..5).
@group(0) @binding(0) var<storage, read_write> summaries: array<u32>;
@group(0) @binding(1) var<storage, read> params: array<u32>;
@group(0) @binding(2) var<storage, read_write> arena: array<u32>;

const LANES = 128u;
alias Pair = vec4<u32>;

struct RangeTotal {
    pair: Pair,
    rows: u32,
}

var<workgroup> scan: array<array<RangeTotal, 128>, 2>;

// Two independent two's-complement additions modulo 2^64.
fn add_pair(a: Pair, b: Pair) -> Pair {
    let g = a.x + b.x;
    let h = a.z + b.z;
    return Pair(g, a.y + b.y + u32(g < a.x), h, a.w + b.w + u32(h < a.z));
}

fn masks(base: u32) -> vec4<u32> {
    return vec4<u32>(summaries[base + 4u], summaries[base + 5u],
                     summaries[base + 6u], summaries[base + 7u]);
}

fn active_rows(base: u32, remaining: u32) -> u32 {
    var bits = masks(base);
    if remaining < LANES {
        let word = remaining >> 5u;
        bits[word] &= (1u << (remaining & 31u)) - 1u;
        for (var i = word + 1u; i < 4u; i++) {
            bits[i] = 0u;
        }
    }
    let n = countOneBits(bits);
    return n.x + n.y + n.z + n.w;
}

@compute @workgroup_size(128)
fn reduce_root(@builtin(local_invocation_index) lane: u32) {
    let nrows = params[4];
    let groups = nrows / LANES + u32(nrows % LANES != 0u);
    let chunk = (groups + LANES - 1u) / LANES;
    let first = lane * chunk;
    let end = min(first + chunk, groups);

    // Both accesses to each prefix word belong to the same invocation.
    // Consume the sum before reusing its low gradient word for a local prefix.
    var sum = Pair(0u);
    var count = 0u;
    for (var g = first; g < end; g++) {
        let base = 8u * g;
        let pair = Pair(summaries[base], summaries[base + 1u],
                        summaries[base + 2u], summaries[base + 3u]);
        sum = add_pair(sum, pair);
        summaries[base] = count;
        count += active_rows(base, nrows - g * LANES);
    }

    // Scan the contiguous range totals, including empty lanes. The final
    // lane receives the root sum and the raw count even for an empty input.
    scan[0][lane] = RangeTotal(sum, count);
    workgroupBarrier();
    var src = 0u;
    for (var step = 1u; step < LANES; step *= 2u) {
        var value = scan[src][lane];
        if lane >= step {
            let prior = scan[src][lane - step];
            value.pair = add_pair(prior.pair, value.pair);
            value.rows += prior.rows;
        }
        src = 1u - src;
        scan[src][lane] = value;
        workgroupBarrier();
    }

    let inclusive = scan[src][lane];
    let preceding = inclusive.rows - count;
    for (var g = first; g < end; g++) {
        summaries[8u * g] += preceding;
    }
    if lane == LANES - 1u {
        arena[0] = inclusive.pair.x;
        arena[1] = inclusive.pair.y;
        arena[2] = inclusive.pair.z;
        arena[3] = inclusive.pair.w;
        arena[4] = inclusive.rows;
    }
}

@compute @workgroup_size(128)
fn scatter_rows(@builtin(workgroup_id) group: vec3<u32>,
                @builtin(local_invocation_index) lane: u32,
                @builtin(num_workgroups) grid: vec3<u32>) {
    let nrows = params[4];
    let logical_groups = nrows / LANES + u32(nrows % LANES != 0u);
    let logical_group = group.x + group.y * grid.x;
    // Uniform return occurs before any summary/arena access.
    if logical_group >= logical_groups { return; }
    let row = logical_group * LANES + lane;
    if row >= nrows { return; }

    let destination = params[5];
    if arena[4] > nrows - nrows / 8u {
        arena[destination + row] = row;
        return;
    }

    let base = logical_group * 8u;
    let bits = masks(base);
    let word = lane >> 5u;
    let bit = 1u << (lane & 31u);
    if (bits[word] & bit) == 0u { return; }

    // Earlier words and lower bits are all valid even in the last group.
    let n = countOneBits(bits.xyz);
    let before = vec4<u32>(0u, n.x, n.x + n.y, n.x + n.y + n.z);
    let rank = before[word] + countOneBits(bits[word] & (bit - 1u));
    arena[destination + summaries[base] + rank] = row;
}
