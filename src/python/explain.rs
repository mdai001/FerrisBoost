//! Python glue for feature importance, SHAP contributions / interactions and
//! leaf indices (`Model.get_score`, `Model.predict(pred_contribs=...)`).
//! Input binding and output shapes are shared across CPU, CUDA and Vulkan.

#[path = "vulkan_explain.rs"]
mod vulkan_explain;

use numpy::ndarray::{ArrayView2, IxDyn};

use super::*;
use crate::explain::{Explainer, Kind};

/// Which explanation `predict` was asked for (at most one).
#[derive(Clone, Copy)]
pub(super) struct ExplainRequest {
    pub contribs: bool,
    pub approx: bool,
    pub interactions: bool,
    pub leaf: bool,
}

impl ExplainRequest {
    pub(super) fn any(self) -> bool {
        self.contribs || self.interactions || self.leaf
    }

    fn kind(self) -> PyResult<Kind> {
        if [self.contribs, self.interactions, self.leaf]
            .iter()
            .filter(|&&f| f)
            .count()
            > 1
        {
            return Err(PyValueError::new_err(
                "pred_contribs, pred_interactions and pred_leaf: one type of prediction at a time",
            ));
        }
        if self.interactions {
            if self.approx {
                return Err(PyValueError::new_err(
                    "pred_interactions=True with approx_contribs=True is not supported: \
                     XGBoost 3.4.1 ignores the feature conditioning there and returns a \
                     diagonal-only matrix. Use exact interactions (approx_contribs=False).",
                ));
            }
            Ok(Kind::Interactions)
        } else if self.contribs {
            Ok(Kind::Contribs {
                approx: self.approx,
            })
        } else {
            Ok(Kind::Leaf)
        }
    }
}

/// The device engine of a call, when `use_gpu` selected it.
#[cfg(feature = "cuda")]
pub(super) type GpuEngine = Option<Arc<crate::backend::cuda::GpuExplainModel>>;
#[cfg(not(feature = "cuda"))]
pub(super) type GpuEngine = Option<std::convert::Infallible>;

/// One batch through the selected engine (CPU workers or the device).
#[allow(clippy::too_many_arguments)]
fn explain_batch(
    explainer: &Explainer,
    gpu: &GpuEngine,
    kind: Kind,
    rows: &[f32],
    n_rows: usize,
    workers: usize,
    pool: &mut Option<std::sync::Arc<rayon::ThreadPool>>,
    margin: Option<&[f32]>,
) -> anyhow::Result<Vec<f32>> {
    #[cfg(feature = "cuda")]
    if let Some(device) = gpu {
        return device.compute(explainer, kind, rows, n_rows, margin);
    }
    #[cfg(not(feature = "cuda"))]
    let _ = gpu;
    explainer.compute_with_margin(kind, rows, n_rows, workers, pool, margin)
}

/// Rough relative cost of one explained row versus a plain prediction row, so
/// small inputs stay serial under automatic worker selection.
const EXPLAIN_WORK_FACTOR: usize = 32;

impl PyModel {
    /// The device engine when `use_gpu` asks for it (an error without CUDA).
    pub(super) fn explain_engine(&self, use_gpu: bool) -> PyResult<GpuEngine> {
        ensure_gpu_prediction_available(use_gpu)?;
        #[cfg(feature = "cuda")]
        if use_gpu {
            return Ok(Some(self.gpu_explainer(0).map_err(to_py_err)?));
        }
        Ok(None)
    }

    /// `Model.get_score`: feature index -> name (`f{i}` when the model has no
    /// names, as XGBoost does) and the importance of every used feature.
    pub(super) fn feature_score_dict<'py>(
        &self,
        py: Python<'py>,
        importance_type: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let kind = crate::explain::Importance::parse(importance_type).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown importance_type {importance_type:?}, expected one of: \
                 \"weight\", \"gain\", \"cover\", \"total_gain\", \"total_cover\""
            ))
        })?;
        let out = PyDict::new(py);
        for (feature, score) in crate::explain::feature_scores(&self.inner, kind) {
            let name = match self.inner.feature_names.get(feature) {
                Some(name) => name.clone(),
                None => format!("f{feature}"),
            };
            out.set_item(name, f64::from(score))?;
        }
        Ok(out)
    }

    /// The schema contract of every file input (predict, `predict_to_parquet`,
    /// explanations, file `base_margin`, file continuation): which column
    /// binding the model uses and whether `header` agrees with it.
    pub(super) fn check_file_schema(
        &self,
        resolved: &crate::source::input::ResolvedInput,
        header: bool,
    ) -> PyResult<()> {
        use crate::source::input::InputFormat;
        use crate::tree::SchemaMode;
        // A model without a recorded schema is bound by name when it has
        // complete feature names (XGBoost models usually do) and refused
        // otherwise: an empty name list is either a positional model or a
        // named one that lost its names, and guessing wrong mis-scores
        // silently.
        let mode = self.inner.file_schema_mode().ok_or_else(|| {
            PyValueError::new_err(
                "this model does not record how its features map to file columns, so a file \
                 cannot be bound to it safely: it has no feature names, and binding by position \
                 would silently mis-score a file whose columns are in another order. Give the \
                 model feature names (for an XGBoost model: set `feature_names` on the Booster \
                 before saving it), train it with this version of FerrisBoost, or use an array / \
                 DataFrame instead of a file",
            )
        })?;
        if mode == SchemaMode::Named && self.inner.feature_names.is_empty() {
            return Err(PyValueError::new_err(
                "model is marked as named but has no feature names",
            ));
        }
        if resolved.format == InputFormat::Parquet && !header {
            return Err(PyValueError::new_err("header=False only applies to CSV"));
        }
        if resolved.format == InputFormat::Csv {
            match (mode, header) {
                (SchemaMode::Named, false) => return Err(PyValueError::new_err(
                    "a model with named features cannot predict on a positional header=False CSV",
                )),
                (SchemaMode::Positional, true) => {
                    return Err(PyValueError::new_err(
                        "a positional model must pass header=False explicitly to predict on CSV",
                    ))
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// `strict_shape=True`: XGBoost's `CalcPredictShape` with the group axis
    /// always present. Values and margins are `(n, groups)` (`(n, 1)` for a
    /// single output, softmax class indices included), contributions
    /// `(n, groups, F + 1)`, interactions `(n, groups, F + 1, F + 1)` and
    /// leaves `(n, rounds, groups, 1)` (one tree per group per round, so the
    /// forest axis is always 1). The default shapes drop the group axis when
    /// there is one group, so this only inserts or splits axes of the finished
    /// array (a view, no copy).
    pub(super) fn strict_shaped<'py>(
        &self,
        out: Bound<'py, PyAny>,
        request: ExplainRequest,
    ) -> PyResult<Bound<'py, PyAny>> {
        let shape: Vec<usize> = out.getattr("shape")?.extract()?;
        let groups = self.inner.num_outputs();
        let new_shape: Vec<usize> = if request.leaf {
            let (rows, trees) = (shape[0], shape[1]);
            if trees % groups != 0 {
                return Err(PyValueError::new_err(format!(
                    "strict_shape with pred_leaf needs whole boosting rounds, but {trees} trees \
                     were used and every round has {groups} (n_trees must be a multiple of {groups})"
                )));
            }
            vec![rows, trees / groups, groups, 1]
        } else {
            // Without a group axis the default shape has one dimension fewer
            // than the strict one: (n,) / (n, F+1) / (n, F+1, F+1).
            let full_dims = if request.interactions {
                4
            } else if request.contribs {
                3
            } else {
                2
            };
            if shape.len() >= full_dims {
                return Ok(out);
            }
            let mut dims = shape;
            dims.insert(1, 1);
            dims
        };
        out.call_method1("reshape", (new_shape,))
    }

    fn explain_output_shape(&self, kind: Kind, rows: usize, n_trees: usize) -> Vec<usize> {
        let nc = self.inner.n_features + 1;
        let k = self.inner.num_outputs();
        let mut dims = vec![rows];
        match kind {
            Kind::Leaf => dims.push(n_trees),
            Kind::Contribs { .. } => {
                if k > 1 {
                    dims.push(k);
                }
                dims.push(nc);
            }
            Kind::Interactions => {
                if k > 1 {
                    dims.push(k);
                }
                dims.push(nc);
                dims.push(nc);
            }
        }
        dims
    }

    /// `predict(pred_contribs / pred_interactions / pred_leaf)`.
    ///
    /// Shapes follow XGBoost with `strict_shape=False`: contributions
    /// `(n, F+1)` (multiclass `(n, K, F+1)`), interactions `(n, F+1, F+1)`
    /// (multiclass `(n, K, F+1, F+1)`), leaves `(n, n_trees)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn predict_explain<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        request: ExplainRequest,
        output_margin: bool,
        n_trees: Option<usize>,
        header: bool,
        predict_threads: usize,
        use_gpu: bool,
        missing: f32,
        margin: Option<&[f32]>,
        vulkan_device: Option<&str>,
    ) -> PyResult<Bound<'py, PyAny>> {
        guard(|| {
            let kind = request.kind()?;
            if output_margin {
                return Err(PyValueError::new_err(
                    "output_margin cannot be combined with pred_contribs / \
                     pred_interactions / pred_leaf: one type of prediction at a time",
                ));
            }
            let upto = n_trees
                .unwrap_or(self.inner.trees.len())
                .min(self.inner.trees.len());
            let explainer = Explainer::new(&self.inner, upto, kind).map_err(to_py_err)?;
            let (leaf_device, mut shap) = match (vulkan_device, kind) {
                (Some(selector), Kind::Leaf) => (Some(selector), None),
                (Some(selector), _) => {
                    let session = py
                        .detach(|| {
                            vulkan_explain::Shap::open(selector, &self.inner, &explainer, kind)
                        })
                        .map_err(to_py_err)?;
                    (None, Some(session))
                }
                (None, _) => (None, None),
            };
            let gpu = self.explain_engine(use_gpu)?;
            let work_per_row = self
                .prediction_work_per_row(upto)
                .saturating_mul(EXPLAIN_WORK_FACTOR);
            let n_features = self.inner.n_features;

            if let Some(specs) = path_specs_of(data)? {
                let resolved = crate::source::input::resolve(&specs)
                    .map_err(|e| PyValueError::new_err(format!("{e}")))?;
                self.check_file_schema(&resolved, header)?;
                // Explanations are exactly zero for a feature no tree splits on, so
                // only the used columns are read; they are scattered into a
                // full-width, zero-filled row block (the output keeps every feature).
                // Compact feature remapping preserves the node order within each tree.
                let (projected, vk) = if let Some(selector) = leaf_device {
                    let compact = self.inference_model().map_err(to_py_err)?;
                    let session =
                        vulkan_predict::Session::open_leaves(py, selector, compact.model(), upto)?;
                    (compact.canonical_features().to_vec(), Some(session))
                } else {
                    (self.inner.used_split_features(upto), None)
                };
                let full_width = projected.len() == n_features;
                let initially_resolved_ingest = resolved_ingest_workers(
                    self.ingest_threads,
                    resolved.format.label(),
                    &resolved.paths,
                    projected.len(),
                    projected.len().max(1),
                );
                let (ingest_workers, predict_worker_cap, _) = prediction_pipeline_workers(
                    self.ingest_threads,
                    predict_threads,
                    initially_resolved_ingest,
                );
                let mut pool = None;
                let mut out: Vec<f32> = Vec::new();
                let k = self.inner.num_outputs();
                let mut row_offset = 0usize;
                let mut full: Vec<f32> = Vec::new();
                let rows = py
                    .detach(|| {
                        crate::source::predict_input::for_each_projected_contiguous_batch(
                            &resolved,
                            &self.inner.feature_names,
                            n_features,
                            &projected,
                            header,
                            ingest_workers,
                            missing,
                            &self.inner.feature_types,
                            self.inner.categories.as_deref(),
                            |batch, n_rows| {
                                let batch_margin = match margin {
                                    Some(m) => {
                                        let end = row_offset
                                            .checked_add(n_rows)
                                            .and_then(|rows| rows.checked_mul(k))
                                            .context("base_margin size overflow")?;
                                        anyhow::ensure!(
                                            end <= m.len(),
                                            "base_margin has fewer rows than the data"
                                        );
                                        Some(&m[row_offset * k..end])
                                    }
                                    None => None,
                                };
                                row_offset += n_rows;
                                if let Some(session) = shap.as_mut() {
                                    let view =
                                        ArrayView2::from_shape((n_rows, projected.len()), batch)?;
                                    return session.append(
                                        view,
                                        (!full_width).then_some(projected.as_slice()),
                                        batch_margin,
                                        &mut out,
                                    );
                                }
                                if let Some(session) = vk.as_ref() {
                                    return Python::attach(|py| -> anyhow::Result<()> {
                                        let x = PyArray1::from_slice(py, batch)
                                            .reshape([n_rows, projected.len()])?;
                                        let leaves = session.leaves(py, &x, upto)?;
                                        out.extend(leaves.readonly().as_array().iter().copied());
                                        Ok(())
                                    });
                                }
                                let batch = if full_width {
                                    batch
                                } else {
                                    if full.len() != n_rows * n_features {
                                        full.clear();
                                        full.resize(n_rows * n_features, 0.0);
                                    }
                                    for (row, src) in full
                                        .chunks_exact_mut(n_features)
                                        .zip(batch.chunks_exact(projected.len()))
                                    {
                                        for (&feature, &value) in projected.iter().zip(src) {
                                            row[feature] = value;
                                        }
                                    }
                                    &full[..]
                                };
                                let workers = resolved_predict_workers(
                                    predict_threads,
                                    predict_worker_cap,
                                    n_rows,
                                    work_per_row,
                                );
                                out.extend(explain_batch(
                                    &explainer,
                                    &gpu,
                                    kind,
                                    batch,
                                    n_rows,
                                    workers,
                                    &mut pool,
                                    batch_margin,
                                )?);
                                Ok(())
                            },
                        )
                    })
                    .map_err(|e| PyValueError::new_err(format!("{e}")))?;
                if let Some(m) = margin {
                    if rows.checked_mul(k) != Some(m.len()) {
                        return Err(PyValueError::new_err(format!(
                            "base_margin has {} values, the files have {rows} rows x {k} outputs",
                            m.len()
                        )));
                    }
                }
                return self.explain_array(py, out, kind, rows, upto);
            }

            // Same in-memory inputs as plain predict: f32 arrays, pandas, pyarrow.
            let x: PyReadonlyArray2<'py, f32> = array_input(py, data)?;
            let shape = x.shape();
            let (n_rows, cols) = (shape[0], shape[1]);
            if cols != n_features {
                return Err(PyValueError::new_err(format!(
                    "model was trained on {n_features} features, got {cols} columns"
                )));
            }
            let view = x.as_array();
            if let Some((r, c)) = view
                .indexed_iter()
                .find(|(_, &v)| v == f32::MAX)
                .map(|(ix, _)| ix)
            {
                return Err(PyValueError::new_err(format!(
                    "prediction data at row {r}, column {c} is f32::MAX: this value is reserved for the missing-value split boundary and is rejected in training and prediction; rescale this feature first"
                )));
            }
            if let Some(selector) = leaf_device {
                if margin
                    .is_some_and(|m| n_rows.checked_mul(self.inner.num_outputs()) != Some(m.len()))
                {
                    return Err(PyValueError::new_err(
                        "base_margin length does not match rows and outputs",
                    ));
                }
                let mut session =
                    vulkan_predict::Session::open_leaves(py, selector, &self.inner, upto)?;
                let result = session.leaves(py, &x, upto)?;
                session.close(py)?;
                return Ok(result.into_any());
            }
            if let Some(mut session) = shap {
                let mut out = Vec::new();
                py.detach(|| session.append(view, None, margin, &mut out))
                    .map_err(to_py_err)?;
                return self.explain_array(py, out, kind, n_rows, upto);
            }
            let gathered;
            let rows: &[f32] = if x.is_c_contiguous() {
                x.as_slice()?
            } else {
                gathered = view.iter().copied().collect::<Vec<f32>>();
                &gathered
            };
            let workers = resolved_predict_workers(
                predict_threads,
                effective_nthread(predict_threads),
                n_rows,
                work_per_row,
            );
            let mut pool = None;
            let out = py
                .detach(|| {
                    explain_batch(
                        &explainer, &gpu, kind, rows, n_rows, workers, &mut pool, margin,
                    )
                })
                .map_err(to_py_err)?;
            self.explain_array(py, out, kind, n_rows, upto)
        })
    }

    fn explain_array<'py>(
        &self,
        py: Python<'py>,
        out: Vec<f32>,
        kind: Kind,
        rows: usize,
        n_trees: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let dims = self.explain_output_shape(kind, rows, n_trees);
        PyArray1::from_vec(py, out)
            .reshape(IxDyn(&dims))
            .map(Bound::into_any)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}
