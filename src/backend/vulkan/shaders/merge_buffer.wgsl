fn partial_value(src: u32) -> u64 {
    return join_words(atomicLoad(&partial[src]), atomicLoad(&partial[src + 1u]));
}

