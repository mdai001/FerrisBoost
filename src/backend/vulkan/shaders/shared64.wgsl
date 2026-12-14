// Buffer and workgroup int64 atomics are separate Vulkan features.
// This file is used only when both were enabled on the logical device.
var<workgroup> partial: array<atomic<u64>, 510>;

fn add_partial(dst: u32, low: u32, high: u32) {
    atomicAdd(&partial[dst >> 1u], join_words(low, high));
}

// After the workgroup barrier a single lane consumes each component once.
// Exchange keeps 64-bit reads and clears on the same atomic path as the sums.
fn partial_value(src: u32) -> u64 {
    return atomicExchange(&partial[src >> 1u], u64(0u));
}

fn clear_partial(lane: u32, width: u32) {
    for (var i = lane; i < width * 2u; i += 64u) {
        _ = atomicExchange(&partial[i], u64(0u));
    }
}
