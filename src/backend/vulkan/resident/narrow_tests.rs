use super::*;

#[test]
fn narrow_grid_covers_crossing_features() {
    let hist = Histogram::Narrow(Mode::Planar32);
    for (end, groups) in [(254, 1), (255, 1), (256, 2), (510, 2), (511, 3)] {
        let mut offsets = vec![0, 3, 253];
        while end - offsets.last().unwrap() > BINS {
            offsets.push(offsets.last().unwrap() + BINS);
        }
        offsets.push(end);
        assert_eq!(hist.groups(&offsets), groups);
    }
}

#[test]
#[ignore = "requires Vulkan storage-buffer int64 atomics and 256 threads"]
fn narrow_bins_match_signed_cpu_sums() -> Result<()> {
    let gpu = Gpu::new(0, None)?;
    ensure!(
        gpu.atomic64 && gpu.max_threads >= 256,
        "unsupported test device"
    );
    let mut pipelines = Narrow::default();
    // Include an empty feature, two crossing features and remapped slots.
    let mut offsets = vec![0u32, 3, 3, 253, 260, 515, 516];
    // More than two stripes, a partial column tile and full-width codes.
    for i in 0..129 {
        offsets.push(offsets.last().unwrap() + if i % 2 == 0 { 255 } else { 173 });
    }
    let slots: Vec<u32> = (0..(offsets.len() - 1) as u32).rev().collect();
    let mut layout = offsets.to_vec();
    layout.extend_from_slice(&slots);
    let features = slots.len();
    let bins = *offsets.last().unwrap() as usize;
    // Exercise all programs on exactly the same adversarial data,
    // independently of the choice for this device.
    for (mode, code) in [
        (
            Mode::Batch2,
            include_bytes!("../shaders/batch2.spv").as_slice(),
        ),
        (
            Mode::Batch,
            include_bytes!("../shaders/batch.spv").as_slice(),
        ),
        (
            Mode::Planar32,
            include_bytes!("../shaders/narrow_planar.spv").as_slice(),
        ),
        (
            Mode::Shared64,
            include_bytes!("../shaders/narrow_shared.spv").as_slice(),
        ),
    ] {
        if mode == Mode::Shared64 && !gpu.shared64 {
            continue;
        }
        pipelines
            .programs
            .insert(mode, Some(gpu.program(code, "narrow_hist", BINDINGS)?));
    }
    let clear = gpu.program(RESIDENT, "level_clear", BINDINGS)?;
    let upload = |bytes: &[u8]| -> Result<Buffer> {
        let b = gpu.buffer(bytes.len().next_multiple_of(4), false, false)?;
        b.write(0, bytes)?;
        Ok(b)
    };
    for n in [1023usize, 1024, 1025, 8193] {
        let mut codes = vec![255u8; n * features];
        let mut pairs = Vec::<[i64; 2]>::new();
        let mut expected = vec![[0i64; 2]; bins];
        for i in 0..n {
            let g = if i % 5 == 0 {
                0x2_ffff_fffe
            } else {
                -0x1_0000_0001
            };
            let pair = if i % 13 == 0 {
                [0, 0]
            } else {
                [g, 0x1_ffff_fffb]
            };
            pairs.push(pair);
            for (f, &slot) in slots.iter().enumerate() {
                let width = (offsets[f + 1] - offsets[f]) as usize;
                if width == 0 || (i + f) % 17 == 0 {
                    continue;
                }
                let bin = if i % 3 == 0 { (i / 3) % width } else { 0 };
                codes[slot as usize * n + i] = bin as u8;
                let dst = &mut expected[offsets[f] as usize + bin];
                dst[0] += pair[0];
                dst[1] += pair[1];
            }
        }
        let mut meta = vec![0u32; 24];
        meta[..8].copy_from_slice(&[n as u32, features as u32, bins as u32, 1, 1, 0, 0, 1]);
        meta[17] = n as u32;
        meta[18] = u32::MAX;
        meta.extend((0..n as u32).rev());
        let data = upload(&codes)?;
        let layout = upload(cast_slice(&layout))?;
        let pairs = upload(cast_slice(&pairs))?;
        let meta = upload(cast_slice(&meta))?;
        let output = gpu.buffer(bins * 16, false, true)?;
        let unused = upload(&[0; 64])?;
        let args = [
            &data, &layout, &pairs, &meta, &output, &unused, &unused, &unused,
        ];
        for mode in [Mode::Planar32, Mode::Shared64, Mode::Batch, Mode::Batch2] {
            if mode == Mode::Shared64 && !gpu.shared64 {
                continue;
            }
            output.write(0, &vec![0xa5; bins * 16])?;
            let mut cmd = gpu.command()?;
            cmd.barrier();
            cmd.bind(&clear, &args)?;
            cmd.dispatch([(bins as u32).div_ceil(64), 1, 1])?;
            cmd.barrier();
            cmd.bind(pipelines.program(mode), &args)?;
            cmd.dispatch([
                n.div_ceil(TILE) as u32,
                Histogram::Narrow(mode).groups(&offsets),
                1,
            ])?;
            cmd.host_barrier();
            cmd.finish()?;
            gpu.submit(&[&cmd])?;
            let mut actual = vec![[0i64; 2]; bins];
            output.read(0, cast_slice_mut(&mut actual))?;
            for (bin, (a, b)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a, b, "{mode:?} rows={n} bin={bin}");
            }
        }
    }
    Ok(())
}

#[test]
fn narrow_choice_tracks_device_and_bin_pressure() {
    assert_eq!(preferred(&[0, 3, 6, 9], 32, true), Some(Mode::Planar32));
    assert_eq!(preferred(&[0, 32, 64], 32, true), Some(Mode::Shared64));
    assert_eq!(preferred(&[0, 32, 64], 64, true), Some(Mode::Planar32));
    assert_eq!(preferred(&[0, 32, 64], 32, false), Some(Mode::Planar32));
    assert_eq!(preferred(&[0, 255, 510], 32, true), None);
    assert_eq!(preferred(&[0, 0], 32, true), None);
}

#[test]
fn column_batches_bound_stripes_and_device_storage() {
    let limit = 4 * COLUMN_BYTES;
    let full: Vec<_> = (0..=2 * STRIPE + 1).map(|i| i * BINS).collect();
    let small: Vec<_> = (0..=2 * STRIPE + 1).map(|i| i * 3).collect();
    let stream = |offsets: &[u32], bytes| batch_mode(offsets, None, 32, 1024, bytes);
    assert_eq!(stream(&small, limit), None);
    assert_eq!(stream(&full[..STRIPE as usize], limit), None);
    assert_eq!(stream(&full, limit - 1), None);
    assert_eq!(stream(&full, limit), Some(Mode::Batch));
    for mode in [Mode::Batch, Mode::Batch2] {
        assert_eq!(mode.groups(&full[..=STRIPE as usize]), 1);
        assert_eq!(mode.groups(&full), 3);
        assert_eq!(mode.groups(&full[..full.len() - 1]), 2);
    }
}

#[test]
fn resident_batch_accounts_for_row_tiles_and_device_limits() {
    use Mode::{Batch, Batch2};
    let full: Vec<_> = (0..=16).map(|i| i * BINS).collect();
    let plan = |tiles, threads, bytes| batch_mode(&full, Some(tiles * TILE), 32, threads, bytes);
    assert_eq!(plan(31, 1024, 32768), None);
    assert_eq!(plan(32, 1024, 32768), Some(Batch2));
    assert_eq!(plan(32, 512, 32768), Some(Batch));
    assert_eq!(plan(32, 1024, 65536), Some(Batch));
    assert_eq!(plan(32, 255, 65536), None);
    assert_eq!(plan(32, 1024, 2 * COLUMN_BYTES - 1), None);
    assert_eq!(plan(32, 1024, 2 * COLUMN_BYTES), Some(Batch2));
    assert_eq!(batch_mode(&[0, 255], Some(65536), 32, 1024, 32768), None);
    assert_eq!(batch_mode(&[0, 2, 7], Some(65536), 32, 1024, 32768), None);
    assert_eq!(batch_mode(&full, Some(65536), 0, 1024, 32768), None);
}

#[test]
fn short_resident_stripes_need_a_dense_frontier_and_enough_row_groups() {
    let pair = [0, 255, 510];
    for subgroup in [16u32, 32, 64] {
        let rows = subgroup as usize * TILE;
        assert_eq!(dense_root(rows, subgroup as usize + 1), None);
        let eligible = dense_root(rows, subgroup as usize);
        assert_eq!(
            batch_mode(&pair, eligible, subgroup, 1024, 32768),
            Some(Mode::Batch2)
        );
        assert_eq!(
            batch_mode(&pair, Some(rows - 1), subgroup, 1024, 32768),
            None
        );
    }
}
