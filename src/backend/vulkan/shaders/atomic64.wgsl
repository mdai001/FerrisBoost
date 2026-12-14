// Native storage-buffer implementation for all training histograms.
// Offsets are in u32 words. Each aligned two-word sum uses one atomic.
@group(0) @binding(4) var<storage, read_write> current_hist: array<atomic<u64>>;

fn join_words(low: u32, high: u32) -> u64 {
    return (u64(high) << 32u) | u64(low);
}

fn add_global(dst: u32, low: u32, high: u32) {
    atomicAdd(&current_hist[dst >> 1u], join_words(low, high));
}
