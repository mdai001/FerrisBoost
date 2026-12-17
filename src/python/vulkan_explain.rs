//! Bounded host batches for native Vulkan explanations.
use std::mem::size_of;

use anyhow::Context;
use numpy::ndarray::{ArrayView2, Axis};

use crate::backend::vulkan::explain::Session;
use crate::explain::{Explainer, Kind};
use crate::tree::Model;

pub(super) struct Shap<'a> {
    session: Session,
    explainer: &'a Explainer<'a>,
    kind: Kind,
    features: usize,
    stride: usize,
    batch_rows: usize,
    scratch: Vec<f32>,
}

impl<'a> Shap<'a> {
    pub(super) fn open(
        selector: &str,
        model: &Model,
        explainer: &'a Explainer<'a>,
        kind: Kind,
    ) -> anyhow::Result<Self> {
        let features = model.n_features;
        // row_width adds the bias column before multiplying by groups.
        features
            .checked_add(1)
            .context("Vulkan SHAP feature count overflows with the bias column")?;
        let stride = explainer
            .row_width(kind)
            .context("One Vulkan SHAP row exceeds the output size limit")?;
        crate::ensure_input!(
            stride <= isize::MAX as usize / size_of::<f32>(),
            "One Vulkan SHAP row is too large for a NumPy array ({stride} values)"
        );
        // Target 16 MiB of transient input and result storage. A single wider
        // row is valid if Session::open accepts it on every selected device.
        const HOST_BYTES: usize = 16 * 1024 * 1024;
        let row_values = features
            .checked_add(stride)
            .context("SHAP row size overflow")?;
        let batch_rows = (HOST_BYTES / size_of::<f32>() / row_values).max(1);
        let session = Session::open(selector, model, explainer.n_trees(), kind)?;
        Ok(Self {
            session,
            explainer,
            kind,
            features,
            stride,
            batch_rows,
            scratch: Vec::new(),
        })
    }

    pub(super) fn append(
        &mut self,
        input: ArrayView2<'_, f32>,
        projection: Option<&[usize]>,
        margin: Option<&[f32]>,
        out: &mut Vec<f32>,
    ) -> anyhow::Result<()> {
        let rows = input.nrows();
        let groups = self.explainer.groups();
        if let Some(values) = margin {
            crate::ensure_input!(
                rows.checked_mul(groups) == Some(values.len()),
                "base_margin has {} values, expected {rows} rows x {groups} outputs",
                values.len()
            );
        }
        if rows == 0 {
            return Ok(());
        }
        let total = rows
            .checked_mul(self.stride)
            .context("SHAP output size overflow")?;
        out.len()
            .checked_add(total)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
            .context("SHAP output too large for a NumPy array")?;

        // Keep a single batch zero-copy. For a larger array, reserve the
        // exact final size once so quadratic outputs don't double in capacity.
        // Later file batches arrive without a known total row count.
        let take_batch = out.is_empty() && rows <= self.batch_rows;
        if !take_batch {
            if out.is_empty() {
                out.try_reserve_exact(total)
            } else {
                out.try_reserve(total)
            }
            .context("cannot allocate Vulkan SHAP output")?;
        }

        let mut offset = 0;
        for chunk in input.axis_chunks_iter(Axis(0), self.batch_rows) {
            let count = chunk.nrows();
            let data: &[f32] = match (projection, chunk.as_slice()) {
                (None, Some(slice)) => slice,
                (projection, _) => {
                    self.scratch.clear();
                    let len = count
                        .checked_mul(self.features)
                        .context("SHAP input size overflow")?;
                    self.scratch.try_reserve(len)?;
                    if let Some(columns) = projection {
                        self.scratch.resize(len, 0.0);
                        for (dst, src) in self
                            .scratch
                            .chunks_exact_mut(self.features)
                            .zip(chunk.rows())
                        {
                            for (&feature, &value) in columns.iter().zip(src) {
                                dst[feature] = value;
                            }
                        }
                    } else {
                        self.scratch.extend(chunk.iter().copied());
                    }
                    &self.scratch
                }
            };
            let end = offset + count;
            let init = margin.map(|m| &m[offset * groups..end * groups]);
            let values = self
                .session
                .compute(self.explainer, self.kind, data, count, init)?;
            anyhow::ensure!(
                values.len() == count * self.stride,
                "unexpected Vulkan SHAP output length"
            );
            if take_batch {
                *out = values;
            } else {
                out.extend(values);
            }
            offset = end;
        }
        Ok(())
    }
}
