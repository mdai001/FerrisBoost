fn merge_partial(dst: u32, src: u32) {
    let low = atomicLoad(&partial[src]);
    let high = atomicLoad(&partial[src + 1u]);
    if (low | high) != 0u {
        add_global(dst, low, high);
    }
}

fn store_partial(dst: u32, src: u32) {
    for (var j = 0u; j < 4u; j++) {
        atomicStore(&current_hist[dst + j], atomicLoad(&partial[src + j]));
    }
}
