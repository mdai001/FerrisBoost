fn merge_partial(dst: u32, src: u32) {
    let value = partial_value(src);
    if value != u64(0u) {
        atomicAdd(&current_hist[dst >> 1u], value);
    }
}

// A single tile owns each bin. Exchange both full 64-bit sums, including
// zeroes. Plain 64-bit stores gave incorrect bins on a Windows Vulkan device.
fn store_partial(dst: u32, src: u32) {
    _ = atomicExchange(&current_hist[dst >> 1u], partial_value(src));
    _ = atomicExchange(&current_hist[(dst >> 1u) + 1u], partial_value(src + 2u));
}
