        let n = min(COLUMNS, features - first);
        let middle = offsets[first + 1u];
        let width0 = middle - offsets[first];
        let width1 = offsets[first + n] - middle;
        if lane < width0 {
            atomicStore(&partial[lane], 0u);
            atomicStore(&partial[lane + PLANE_BINS], 0u);
            atomicStore(&partial[lane + 2u * PLANE_BINS], 0u);
            atomicStore(&partial[lane + 3u * PLANE_BINS], 0u);
        }
        if lane < width1 {
            let bin = 255u + lane;
            atomicStore(&partial[bin], 0u);
            atomicStore(&partial[bin + PLANE_BINS], 0u);
            atomicStore(&partial[bin + 2u * PLANE_BINS], 0u);
            atomicStore(&partial[bin + 3u * PLANE_BINS], 0u);
        }
        workgroupBarrier();
