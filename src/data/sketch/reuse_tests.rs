use super::{build_summary, compress, merge_into, Entry, FeatureSketch, SketchScratch};

fn bits(entries: &[Entry]) -> Vec<[u32; 4]> {
    entries
        .iter()
        .map(|e| [e.value, e.weight, e.rmin, e.rmax].map(f32::to_bits))
        .collect()
}

// Stable sorting keeps the left input first on ties, including opposite signed zeros.
fn reference(a: &[Entry], b: &[Entry]) -> Vec<Entry> {
    let mut tagged: Vec<_> = a
        .iter()
        .map(|&e| (0, e))
        .chain(b.iter().map(|&e| (1, e)))
        .collect();
    tagged.sort_by(|x, y| x.1.value.partial_cmp(&y.1.value).unwrap());
    let mut ranks = [0.0_f32; 2];
    let mut result: Vec<Entry> = Vec::new();
    for (side, mut entry) in tagged {
        ranks[side] = entry.rmax;
        entry.rmin += ranks[1 - side];
        entry.rmax += ranks[1 - side];
        if let Some(prev) = result.last_mut().filter(|p| p.value == entry.value) {
            prev.weight += entry.weight;
            prev.rmin = prev.rmin.min(entry.rmin);
            prev.rmax = prev.rmax.max(entry.rmax);
        } else {
            result.push(entry);
        }
    }
    result
}

#[test]
fn stable_merge_preserves_zero_sign_and_weight_order() {
    let e = |value, weight, rmin, rmax| Entry {
        value,
        weight,
        rmin,
        rmax,
    };
    let a = [
        e(-2., 0.5, 0., 0.5),
        e(-0., 16_777_216., 0.5, 16_777_216.),
        e(3., 4., 16_777_216., 16_777_220.),
    ];
    let b = [
        e(0., 1., 0., 1.),
        e(0., 1., 1., 2.),
        e(1., 0.25, 2., 2.25),
        e(3., 2., 2.25, 4.25),
    ];
    let mut out = Vec::new();
    let cases: [(&[Entry], &[Entry]); 5] = [(&a, &b), (&b, &a), (&a, &[]), (&[], &a), (&[], &[])];
    for (left, right) in cases {
        merge_into(left, right, &mut out);
        assert_eq!(bits(&out), bits(&reference(left, right)));
    }
}

#[test]
fn scratch_survives_compressed_levels_and_partial_columns() {
    let mut scratch = SketchScratch::default();
    for distinct in [97, 3, 131] {
        let mut plain = FeatureSketch::new(2);
        let mut buffered = FeatureSketch::new(2);
        let limit = plain.limit;
        let mut levels: Vec<Option<Vec<Entry>>> = Vec::new();
        let mut pending = Vec::new();
        let mut total = 0.0_f32;
        for i in 0..13 * limit + 7 {
            let v = (i % distinct) as f32 - 1.0;
            let weight = [0.25, 1.5, 3.0][i % 3];
            for (x, w) in [(f32::NAN, 2.), (99., 0.), (v, weight)] {
                plain.push(x, w);
                buffered.push_buffered(x, w, &mut scratch);
            }
            total += weight;
            pending.push((v, weight));
            if pending.len() != limit {
                continue;
            }
            let mut carry = Vec::new();
            build_summary(&mut pending, &mut carry);
            pending.clear();
            let mut depth = 0;
            while let Some(old) = levels.get_mut(depth).and_then(Option::take) {
                carry = compress(&reference(&old, &carry), limit);
                depth += 1;
            }
            if depth == levels.len() {
                levels.push(None);
            }
            levels[depth] = Some(carry);
        }
        for sketch in [&plain, &buffered] {
            assert_eq!(sketch.total_weight().to_bits(), total.to_bits());
            assert_eq!(sketch.buffer, pending);
            assert_eq!(sketch.levels.len(), levels.len());
            for (got, want) in sketch.levels.iter().zip(&levels) {
                assert_eq!(got.as_deref().map(bits), want.as_deref().map(bits));
            }
        }
        assert_eq!(bits(plain.collapse()), bits(buffered.collapse()));
        assert_eq!(plain.cuts(2), buffered.cuts(2));
    }
}

#[test]
fn categorical_push_ignores_missing_and_counts_zero_weight_codes() {
    let mut scratch = SketchScratch::default();
    let mut plain = FeatureSketch::new_categorical();
    let mut buffered = FeatureSketch::new_categorical();
    for (x, w) in [(f32::NAN, 1.), (1., 2.), (3., 0.), (-1., 1.), (0.5, 2.)] {
        plain.push(x, w);
        buffered.push_buffered(x, w, &mut scratch);
    }
    for sketch in [&mut plain, &mut buffered] {
        assert_eq!(sketch.invalid_category(), Some(-1.));
        assert_eq!(sketch.cuts(2), vec![1., 2., 3.]);
        assert!(sketch.buffer.is_empty() && sketch.levels.is_empty());
    }
}
