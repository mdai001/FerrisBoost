        // Two 256-lane ranges flush the two independent feature slices.
        let column = lane / 256u;
        let bin = lane % 256u;
        if column < n {
            let feature = first + column;
            let begin = offsets[feature];
            if bin < offsets[feature + 1u] - begin {
                let dst = (hist_slot * bins_per_node + begin + bin) * 4u;
                let local = (column * 255u + bin) * 4u;
                if count <= ${tile}u {
                    store_partial(dst, local);
                } else {
                    merge_partial(dst, local);
                    merge_partial(dst + 2u, local + 2u);
                }
            }
        }
