use super::Basic;
use crate::backend::vulkan::gpu::Gpu;
use crate::types::{GradPairFixed, RowId};

const ROWS: usize = 2051;

fn run_width_case(
    basic: &mut Basic,
    code_width: usize,
    feature_bins: &[u32],
) -> anyhow::Result<()> {
    let mut offsets = Vec::with_capacity(feature_bins.len() + 1);
    offsets.push(0u32);
    for &count in feature_bins {
        offsets.push(offsets.last().copied().unwrap() + count);
    }
    let total_bins = *offsets.last().unwrap() as usize;

    // Feature-major input, with a hot bin, varying low-frequency bins, and an
    // out-of-range missing code in each feature.
    let mut packed = Vec::with_capacity(ROWS * feature_bins.len() * code_width);
    let mut feature_codes = Vec::with_capacity(feature_bins.len());
    for (feature, &count) in feature_bins.iter().enumerate() {
        let mut codes = Vec::with_capacity(ROWS);
        for row in 0..ROWS {
            let code = if row % 97 == 0 {
                count // missing / invalid code must be skipped
            } else if row % 5 != 0 {
                (feature as u32 + 1) % count // hotspot
            } else {
                ((row * 37 + feature * 11) as u32) % count
            };
            codes.push(code);
            match code_width {
                1 => packed.push(code as u8),
                2 => packed.extend_from_slice(&(code as u16).to_le_bytes()),
                _ => unreachable!(),
            }
        }
        feature_codes.push(codes);
    }

    let pairs: Vec<GradPairFixed> = (0..ROWS)
        .map(|row| GradPairFixed {
            // Both signs and low-word carry boundaries are exercised repeatedly
            // in the hot bins.
            grad: if row % 2 == 0 {
                -4_294_967_297
            } else {
                4_294_967_295
            },
            hess: if row % 5 == 0 {
                -4_294_967_299
            } else {
                8_589_934_591
            },
        })
        .collect();

    let all_rows: Vec<RowId> = (0..ROWS as RowId).collect();
    let reordered_subset: Vec<RowId> = (0..ROWS as RowId)
        .filter(|&row| row % 3 != 1)
        .rev()
        .collect();
    let empty: Vec<RowId> = Vec::new();
    let mut all_out = vec![GradPairFixed::default(); total_bins];
    let mut subset_out = vec![GradPairFixed::default(); total_bins];
    let mut empty_out = vec![GradPairFixed { grad: 9, hess: -9 }; total_bins];
    let mut targets = [
        (all_rows.as_slice(), all_out.as_mut_slice()),
        (reordered_subset.as_slice(), subset_out.as_mut_slice()),
        (empty.as_slice(), empty_out.as_mut_slice()),
    ];
    basic.build(&packed, code_width, &offsets, &pairs, &mut targets, None)?;
    // Reusing immutable fixed pairs must preserve the original row stride,
    // even when the largest requested partition is only a reordered subset.
    let external = basic.pairs.as_ref().unwrap().clone();
    let mut reused = vec![GradPairFixed::default(); total_bins];
    basic.build(
        &packed,
        code_width,
        &offsets,
        &[],
        &mut [(reordered_subset.as_slice(), reused.as_mut_slice())],
        Some((&external, ROWS)),
    )?;
    assert!(basic.pairs.is_none());
    drop(targets);
    assert_eq!(reused, subset_out);

    for (rows, actual, label) in [
        (all_rows.as_slice(), all_out.as_slice(), "all rows"),
        (
            reordered_subset.as_slice(),
            subset_out.as_slice(),
            "reordered subset",
        ),
    ] {
        let mut expected = vec![GradPairFixed::default(); total_bins];
        for &row in rows {
            let row = row as usize;
            for (feature, codes) in feature_codes.iter().enumerate() {
                let bin = codes[row];
                if bin < feature_bins[feature] {
                    let pair = &mut expected[offsets[feature] as usize + bin as usize];
                    pair.grad += pairs[row].grad;
                    pair.hess += pairs[row].hess;
                }
            }
        }
        assert_eq!(actual, expected, "{label}, code width {code_width}");
    }
    assert!(
        empty_out
            .iter()
            .all(|pair| *pair == GradPairFixed::default()),
        "empty selection must clear every output bin"
    );
    // Whole-vector equality above also verifies all untouched bins are zero.
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device; run explicitly on the selected local adapter"]
fn basic_histogram_u8_u16_exact_conformance() -> anyhow::Result<()> {
    let gpu = Gpu::new(0, None)?;
    let mut basic = Basic::new(gpu)?;
    run_width_case(&mut basic, 1, &[3, 7, 2])?;
    run_width_case(&mut basic, 2, &[257, 1000, 13])?;
    Ok(())
}
