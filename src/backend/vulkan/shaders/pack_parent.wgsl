// Save nonzero fixed-point pairs. Each 64-bin group owns one header:
// two presence masks, absolute payload base (in pairs), and a spare word.
alias Pair = vec4<u32>;
struct Packed {
    next: atomic<u32>,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    data: array<Pair>,
}
@group(0) @binding(3) var<storage, read> params: array<u32>;
@group(0) @binding(4) var<storage, read> source: array<Pair>;
@group(0) @binding(5) var<storage, read_write> dest: Packed;
var<workgroup> masks: array<atomic<u32>, 2>;
var<workgroup> base: u32;

@compute @workgroup_size(64)
fn pack_parent(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(num_workgroups) grid: vec3<u32>,
               @builtin(local_invocation_index) lane: u32) {
    let block = group.y * grid.x + group.x;
    let size = params[2] * params[4];
    if block * 64u >= size { return; }
    if lane < 2u { atomicStore(&masks[lane], 0u); }
    workgroupBarrier();
    let bin = block * 64u + lane;
    var value = Pair(0u);
    if bin < size { value = source[bin]; }
    let live = any(value != Pair(0u));
    let bit = 1u << (lane & 31u);
    if live { atomicOr(&masks[lane >> 5u], bit); }
    workgroupBarrier();
    let lo = atomicLoad(&masks[0]);
    let hi = atomicLoad(&masks[1]);
    if lane == 0u {
        let count = countOneBits(lo) + countOneBits(hi);
        base = (size + 63u) / 64u;
        if count > 0u { base += atomicAdd(&dest.next, count); }
        dest.data[block] = Pair(lo, hi, 1u + base, 0u);
    }
    workgroupBarrier();
    if live {
        let high = lane >= 32u;
        let rank = countOneBits(select(lo, hi, high) & (bit - 1u))
                 + select(0u, countOneBits(lo), high);
        dest.data[base + rank] = value;
    }
}
