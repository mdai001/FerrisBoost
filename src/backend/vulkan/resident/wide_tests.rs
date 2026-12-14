use super::*;

#[test]
#[ignore = "requires Vulkan int64 atomics, 256 threads, and 16 KiB shared memory"]
fn wide_planar32_histogram_matches_signed_cpu_sums() -> Result<()> {
    let gpu = Gpu::new(0, None)?;
    ensure!(
        gpu.atomic64 && gpu.max_threads >= 256 && gpu.shared_bytes >= 16 * 1024,
        "unsupported test device"
    );
    for plan in [WideBatch::L256, WideBatch::L512, WideBatch::L1024] {
        let (lanes, _, code) = plan.shape();
        if gpu.max_threads < lanes {
            continue;
        }
        let program = gpu.program(code, "wide_hist", BINDINGS)?;
        let clear = gpu.program(RESIDENT, "level_clear", BINDINGS)?;

        // The first six widths cover empty, narrow-boundary and full-width columns;
        // the rest force more than one 16-column feature group.
        let mut widths = vec![0u32, 256, 257, 511, 1000, 1024];
        widths.extend((0..19).map(|i| [17, 255, 513, 1024][i % 4]));
        let mut offsets = Vec::with_capacity(widths.len() + 1);
        offsets.push(0u32);
        for width in widths {
            offsets.push(offsets.last().copied().unwrap() + width);
        }
        let features = offsets.len() - 1;
        let bins = *offsets.last().unwrap() as usize;
        let slots: Vec<u32> = (0..features as u32).rev().collect();
        let mut layout = offsets.clone();
        layout.extend_from_slice(&slots);

        let upload = |bytes: &[u8]| -> Result<Buffer> {
            let buffer = gpu.buffer(bytes.len().next_multiple_of(4), false, false)?;
            buffer.write(0, bytes)?;
            Ok(buffer)
        };

        for n in [
            1usize, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096,
            4097, 8191, 8192, 8193, 16385,
        ] {
            // Planar u16 codes; 65535 is missing and all valid edge codes are
            // generated below from each feature's own width.
            let mut codes = vec![u16::MAX; n * features];
            let mut pairs = Vec::<[i64; 2]>::with_capacity(n);
            let mut expected = vec![[0i64; 2]; bins];
            for row in 0..n {
                let pair = if row % 5 == 0 {
                    [0x2_ffff_fffe, -0x1_0000_0001]
                } else {
                    [-0x2_0000_0003, 0x1_ffff_fffb]
                };
                pairs.push(pair);
                for feature in 0..features {
                    let width = (offsets[feature + 1] - offsets[feature]) as usize;
                    if width == 0 || (row + feature) % 17 == 0 {
                        continue;
                    }
                    let code = match (row + feature) % 4 {
                        0 => 0,
                        1 => width - 1,
                        2 => (row * 31 + feature * 7) % width,
                        _ => (row + feature) % width,
                    };
                    codes[slots[feature] as usize * n + row] = code as u16;
                    let dst = &mut expected[offsets[feature] as usize + code];
                    dst[0] += pair[0];
                    dst[1] += pair[1];
                }
            }

            // Header starts with the row stride and two-byte bin width. One flat
            // node covers the whole row set; row IDs are explicit and reversed.
            let mut meta = vec![0u32; 24];
            meta[..8].copy_from_slice(&[n as u32, features as u32, bins as u32, 2, 1, 0, 0, 1]);
            meta[17] = n as u32;
            meta[18] = u32::MAX;
            meta.extend((0..n as u32).rev());

            let data = upload(cast_slice(&codes))?;
            let layout = upload(cast_slice(&layout))?;
            let pairs = upload(cast_slice(&pairs))?;
            let meta = upload(cast_slice(&meta))?;
            let output = gpu.buffer(bins * 16, false, true)?;
            let unused = upload(&[0; 64])?;
            let bindings = [
                &data, &layout, &pairs, &meta, &output, &unused, &unused, &unused,
            ];

            output.write(0, &vec![0xa5; bins * 16])?;
            let mut command = gpu.command()?;
            command.barrier();
            command.bind(&clear, &bindings)?;
            command.dispatch([(bins as u32).div_ceil(64), 1, 1])?;
            command.barrier();
            command.bind(&program, &bindings)?;
            command.dispatch([
                n.div_ceil(plan.tile_rows()) as u32,
                Histogram::WideBatch(plan).groups(&offsets),
                1,
            ])?;
            command.host_barrier();
            command.finish()?;
            gpu.submit(&[&command])?;

            let mut actual = vec![[0i64; 2]; bins];
            output.read(0, cast_slice_mut(&mut actual))?;
            for (bin, (got, want)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(got, want, "rows={n} bin={bin}");
            }
        }
    }
    Ok(())
}

#[test]
fn wide_batch_requires_capacity_and_parallel_work() {
    let offsets: Vec<_> = (0..=64).map(|i| i * 1024).collect();

    use WideBatch::*;
    let plan = |rows, threads| WideBatch::plan(&offsets, rows, 8, threads, 16384, 32);
    assert_eq!(plan(65536, 1024), Some(L1024));
    assert_eq!(plan(65535, 1024), Some(L512));
    assert_eq!(plan(65536, 512), Some(L512));
    assert_eq!(plan(8192, 1024), Some(L256));
    assert_eq!(plan(8192, 255), None);
    assert_eq!(plan(8191, 1024), None);
    assert_eq!(WideBatch::plan(&offsets, 65536, 8, 1024, 16383, 32), None);
    assert_eq!(
        WideBatch::plan(&offsets[..32], 65536, 8, 1024, 16384, 32),
        None
    );
    assert_eq!(
        WideBatch::plan(&offsets, 65536, 64, 1024, 16384, 32),
        Some(L1024)
    );
    assert_eq!(WideBatch::plan(&offsets, 65536, 128, 1024, 16384, 32), None);
    let mut oversized = offsets;
    oversized[40] += 1;
    assert_eq!(WideBatch::plan(&oversized, 65536, 8, 1024, 16384, 32), None);
}

#[test]
fn wide_tiles_stay_node_local_and_skip_derived_siblings() {
    let nodes = [
        [0, 8193, u32::MAX, 0],
        [0, 0, 0, 0],
        [8193, 4097, u32::MAX, 0],
    ];
    let compact = |plan| compact_tiles(&nodes, 5, Histogram::WideBatch(plan).tile_rows());
    assert_eq!(compact(WideBatch::L512), [0, 256, 512, 2, 258]);
    assert_eq!(compact(WideBatch::L1024), [0, 256, 2]);
    assert!(compact_tiles(&nodes, 2, 8192).is_empty());
}
