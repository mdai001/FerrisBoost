// Keep carry propagation exact when shared int64 atomics are unavailable.
var<workgroup> partial: array<atomic<u32>, 1020>;

fn add_partial(dst: u32, low: u32, high: u32) {
    let old = atomicAdd(&partial[dst], low);
    atomicAdd(&partial[dst + 1u], high + u32(old + low < old));
}

fn clear_partial(lane: u32, width: u32) {
    for (var i = lane; i < width * 4u; i += 64u) {
        atomicStore(&partial[i], 0u);
    }
}
