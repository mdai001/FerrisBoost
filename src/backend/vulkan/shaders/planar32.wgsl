// Each 64-bit component occupies a low and high plane. The input and
// output contract is still four interleaved u32 words per bin.
var<workgroup> partial: array<atomic<u32>, 1020>;

fn plane_index(word: u32) -> u32 {
    return (word & 2u) * 255u + (word >> 2u);
}

fn add_partial(word: u32, low: u32, high: u32) {
    let i = plane_index(word);
    let old = atomicAdd(&partial[i], low);
    atomicAdd(&partial[i + 255u], high + u32(old + low < old));
}

// A workgroup barrier separates every update from these loads.
fn partial_value(word: u32) -> u64 {
    let i = plane_index(word);
    return join_words(atomicLoad(&partial[i]), atomicLoad(&partial[i + 255u]));
}
