@group(0) @binding(4) var<storage, read_write> current_hist: array<atomic<u32>>;

fn add_global(dst: u32, low: u32, high: u32) {
    let old = atomicAdd(&current_hist[dst], low);
    atomicAdd(&current_hist[dst + 1u], high + u32(old + low < old));
}
