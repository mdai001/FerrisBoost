//! NumPy and file prediction adapters for the native Vulkan executor.
use super::*;
use numpy::ndarray::{ArrayView2, Axis};
use numpy::PyArray2;

pub(super) enum Device<'a> {
    Cuda(CudaPrediction),
    Vulkan(&'a str),
}

pub(super) fn device(selector: Option<&str>, use_gpu: bool) -> PyResult<Device<'_>> {
    let Some(selector) = selector else {
        return Ok(Device::Cuda(CudaPrediction::Legacy(use_gpu)));
    };
    match selector {
        "cuda" => Ok(Device::Cuda(CudaPrediction::Explicit(0))),
        "cpu" if !use_gpu => Ok(Device::Cuda(CudaPrediction::Legacy(false))),
        "cpu" => Err(PyValueError::new_err(
            "device='cpu' conflicts with use_gpu=True",
        )),
        s if s.starts_with("cuda:") => {
            let field = &s[5..];
            let ordinal = field
                .parse::<u32>()
                .ok()
                .filter(|&n| n <= i32::MAX as u32 && field.bytes().all(|b| b.is_ascii_digit()))
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "expected cuda:N with one nonnegative CUDA device ordinal, got {s:?}"
                    ))
                })?;
            Ok(Device::Cuda(CudaPrediction::Explicit(ordinal as usize)))
        }
        s if s == "vulkan" || s.starts_with("vulkan:") => {
            if use_gpu {
                return Err(PyValueError::new_err(
                    "Vulkan prediction conflicts with use_gpu=True (CUDA)",
                ));
            }
            if let Some(indices) = s.strip_prefix("vulkan:") {
                let mut seen = std::collections::HashSet::new();
                for field in indices.split(',') {
                    let ordinal = field.parse::<u32>().ok().filter(|_| field.bytes().all(|b| b.is_ascii_digit()))
                        .ok_or_else(|| PyValueError::new_err("expected Vulkan device selector vulkan:N[,M...] with unsigned ordinals"))?;
                    if !seen.insert(ordinal) {
                        return Err(PyValueError::new_err(format!(
                            "duplicate Vulkan device ordinal {ordinal}"
                        )));
                    }
                }
            }
            Ok(Device::Vulkan(s))
        }
        _ => Err(PyValueError::new_err(format!(
            "unsupported prediction device {selector:?}"
        ))),
    }
}

pub(super) struct Session {
    backend: Option<crate::backend::vulkan::predict::Session>,
    columns: Option<Vec<usize>>,
    outputs: usize,
}

// Bound temporary packing even for strided arrays. The executor shards each
// batch itself. File readers already supply compact, bounded batches.
const PACK_FLOATS: usize = 16 * 1024 * 1024 / std::mem::size_of::<f32>();

fn predict_rows(
    view: ArrayView2<'_, f32>,
    columns: Option<&[usize]>,
    outputs: usize,
    init: Option<&[f32]>,
    pack_floats: usize,
    mut run: impl FnMut(&[f32], usize, usize, Option<&[f32]>) -> anyhow::Result<Vec<f32>>,
) -> anyhow::Result<Vec<f32>> {
    let (rows, source_width) = view.dim();
    if let Some(columns) = columns {
        crate::ensure_input!(
            columns.iter().all(|&i| i < source_width),
            "Prediction feature outside matrix width"
        );
    } else if let Some(data) = view.as_slice() {
        return run(data, rows, source_width, init);
    }
    let width = columns.map_or(source_width, |c| c.len());
    if rows == 0 || width == 0 || outputs == 0 {
        return run(&[], rows, width, init);
    }
    let batch = (pack_floats / width.max(outputs)).max(1).min(rows);
    let len = rows
        .checked_mul(outputs)
        .context("Prediction output size overflow")?;
    crate::ensure_input!(
        len <= isize::MAX as usize / 4,
        "Prediction output too large"
    );
    if let Some(values) = init {
        crate::ensure_input!(
            values.len() == len,
            "base_margin has {} values, the data has {rows} rows x {outputs} outputs",
            values.len()
        );
    }
    let mut result = Vec::with_capacity(if batch == rows { 0 } else { len });
    let mut packed = Vec::with_capacity(batch * width);
    for chunk in view.axis_chunks_iter(Axis(0), batch) {
        packed.clear();
        if let Some(columns) = columns {
            for row in chunk.rows() {
                packed.extend(columns.iter().map(|&i| row[i]));
            }
        } else {
            packed.extend(chunk.iter().copied());
        }
        let start = result.len();
        let margins = init.map(|v| &v[start..start + chunk.nrows() * outputs]);
        let part = run(&packed, chunk.nrows(), width, margins)?;
        if batch == rows {
            return Ok(part);
        }
        result.extend_from_slice(&part);
    }
    Ok(result)
}

fn remap_splits(trees: &mut [crate::tree::Tree], columns: &[usize]) -> anyhow::Result<()> {
    for tree in trees {
        for node in tree.nodes.iter_mut().filter(|node| !node.is_leaf) {
            let index = columns
                .binary_search(&(node.feat as usize))
                .map_err(|_| crate::input_err!("Invalid prediction feature"))?;
            node.feat = u32::try_from(index).context("Compact feature id exceeds u32")?;
        }
    }
    Ok(())
}

impl Session {
    pub(super) fn open(
        py: Python<'_>,
        selector: &str,
        model: &Model,
        upto: usize,
    ) -> PyResult<Self> {
        Self::open_for(py, selector, model, upto, false)
    }

    pub(super) fn open_leaves(
        py: Python<'_>,
        selector: &str,
        model: &Model,
        upto: usize,
    ) -> PyResult<Self> {
        Self::open_array(py, selector, model, upto, true, None)
    }

    fn open_array(
        py: Python<'_>,
        selector: &str,
        model: &Model,
        upto: usize,
        leaves: bool,
        owner: Option<&PyModel>,
    ) -> PyResult<Self> {
        // Leaf file batches arrive in compact coordinates already. Compute
        // the prefix in the supplied model's coordinates in either case.
        let trees = &model.trees[..upto.min(model.trees.len())];
        let mut columns = model.used_split_features(upto);
        if columns == [0] && trees.iter().all(|t| t.nodes.iter().all(|n| n.is_leaf)) {
            columns.clear();
        }
        let mut session = if columns.iter().copied().eq(0..columns.len()) {
            Self::open_for(py, selector, model, upto, leaves)?
        } else if let Some(owner) = owner.filter(|_| trees.len() == model.trees.len()) {
            let compact = owner.inference_model().map_err(to_py_err)?;
            Self::open_for(py, selector, compact.model(), upto, leaves)?
        } else {
            // Only split indices change. Preserve tree order (including partial
            // output rounds), local node ids, categorical masks and defaults.
            let mut mapped = model.slice_rounds(0, 0);
            mapped.n_features = columns.len();
            mapped.trees.extend_from_slice(trees);
            remap_splits(&mut mapped.trees, &columns).map_err(to_py_err)?;
            Self::open_for(py, selector, &mapped, upto, leaves)?
        };
        if columns.len() != model.n_features {
            session.columns = Some(columns);
        }
        Ok(session)
    }

    fn open_for(
        py: Python<'_>,
        selector: &str,
        model: &Model,
        upto: usize,
        leaves: bool,
    ) -> PyResult<Self> {
        let backend = py
            .detach(|| {
                crate::backend::vulkan::predict::Session::open(selector, model, upto, leaves)
            })
            .map_err(to_py_err)?;
        Ok(Self {
            backend: Some(backend),
            columns: None,
            outputs: model.num_outputs(),
        })
    }

    pub(super) fn leaves_slice(
        &self,
        data: &[f32],
        rows: usize,
        width: usize,
        trees: usize,
    ) -> anyhow::Result<Vec<f32>> {
        self.backend
            .as_ref()
            .context("Closed prediction session")?
            .predict(data, rows, width, None, Some(trees))
    }

    pub(super) fn margins_slice(
        &self,
        data: &[f32],
        rows: usize,
        width: usize,
        init: Option<&[f32]>,
    ) -> anyhow::Result<Vec<f32>> {
        self.backend
            .as_ref()
            .context("Closed prediction session")?
            .predict(data, rows, width, init, None)
    }

    pub(super) fn leaves<'py>(
        &self,
        py: Python<'py>,
        matrix: &Bound<'py, PyArray2<f32>>,
        trees: usize,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let rows = matrix.shape()[0];
        let input = matrix.readonly();
        let view = input.as_array();
        let result = py
            .detach(|| {
                predict_rows(
                    view,
                    self.columns.as_deref(),
                    trees,
                    None,
                    PACK_FLOATS,
                    |data, n, width, _| self.leaves_slice(data, n, width, trees),
                )
            })
            .map_err(to_py_err)?;
        PyArray1::from_vec(py, result).reshape([rows, trees])
    }

    pub(super) fn margins(
        &self,
        py: Python<'_>,
        matrix: &Bound<'_, PyArray2<f32>>,
        init: Option<&[f32]>,
    ) -> PyResult<Vec<f32>> {
        let input = matrix.readonly();
        let view = input.as_array();
        py.detach(|| {
            predict_rows(
                view,
                self.columns.as_deref(),
                self.outputs,
                init,
                PACK_FLOATS,
                |data, n, width, margins| self.margins_slice(data, n, width, margins),
            )
        })
        .map_err(to_py_err)
    }

    pub(super) fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        let backend = self.backend.take();
        py.detach(move || drop(backend));
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn predict<'py>(
    model: &PyModel,
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    selector: &str,
    output_margin: bool,
    n_trees: Option<usize>,
    header: bool,
    predict_threads: usize,
    missing: f32,
    margin: &margin::PredictMargin,
) -> PyResult<Bound<'py, PyAny>> {
    model
        .require_prediction_link(output_margin)
        .map_err(to_py_err)?;
    let upto = n_trees.unwrap_or(model.inner.trees.len());
    let paths = path_specs_of(data)?;
    let mut session = if paths.is_some() {
        let compact = model.inference_model().map_err(to_py_err)?;
        Session::open(py, selector, compact.model(), upto)?
    } else {
        Session::open_array(py, selector, &model.inner, upto, false, Some(model))?
    };
    let result = if let Some(paths) = paths {
        model.predict_files_from(
            py,
            paths,
            output_margin,
            n_trees,
            header,
            predict_threads,
            CudaPrediction::Legacy(false),
            missing,
            None,
            Some((&session, &margin.columns)),
        )
    } else {
        let x = array_input(py, data)?;
        let rows = x.shape()[0];
        let width = model.inner.n_features;
        if x.shape()[1] != width {
            return Err(PyValueError::new_err(format!(
                "model was trained on {width} features, got {} columns",
                x.shape()[1]
            )));
        }
        reject_reserved_max(&x)?;
        let mut margins = session.margins(py, &x, margin.values.as_deref())?;
        let labels = model
            .transform_margins(&mut margins, output_margin)
            .map_err(to_py_err)?;
        let outputs = model.inner.num_outputs();
        if let Some(labels) = labels {
            Ok(PyArray1::from_vec(py, labels).into_any())
        } else if outputs > 1 {
            Ok(PyArray1::from_vec(py, margins)
                .reshape([rows, outputs])?
                .into_any())
        } else {
            Ok(PyArray1::from_vec(py, margins).into_any())
        }
    };
    let closed = session.close(py);
    let result = result?;
    closed?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::{predict_rows, remap_splits};
    use numpy::ndarray::{arr2, Array2, Axis, Slice};

    #[test]
    fn remapping_preserves_categorical_and_missing_routes_and_local_ids() {
        let mut tree = crate::tree::Tree::default();
        tree.push_leaf(0., 1.);
        tree.split_leaf(0, 5, 0., true, 1., -1., 1., 1., 1.);
        tree.nodes[0].cats = Some(vec![1u32 << 2].into_boxed_slice());
        let mut mapped = [tree.clone()];
        remap_splits(&mut mapped, &[1, 5]).unwrap();
        let root = &mapped[0].nodes[0];
        assert_eq!(root.feat, 1);
        assert_eq!((root.left, root.right), (1, 2));
        assert_eq!(root.cats, tree.nodes[0].cats);
        for x in [2., 3., f32::NAN] {
            assert_eq!(
                tree.leaf_value(&[0., 0., 0., 0., 0., x]),
                mapped[0].leaf_value(&[0., x])
            );
        }
    }

    #[test]
    fn identity_borrows_contiguous_storage() {
        let x = arr2(&[[1., 2.], [3., 4.]]);
        let out = predict_rows(x.view(), None, 1, None, 1, |data, rows, width, _| {
            assert_eq!(data.as_ptr(), x.as_ptr());
            assert_eq!((rows, width), (2, 2));
            Ok(vec![1., 3.])
        })
        .unwrap();
        assert_eq!(out, [1., 3.]);
    }

    #[test]
    fn strided_projection_keeps_codes_missing_bits_and_margin_order() {
        let missing = f32::from_bits(0x7fc0_1234);
        let x = arr2(&[[1., 2., 3.], [9., 8., 7.], [missing, -0., 4.]]);
        let mut view = x.t();
        view.invert_axis(Axis(0));
        let margins = [10., 11., 20., 21., 30., 31.];
        let mut batches = Vec::new();
        let out = predict_rows(
            view,
            Some(&[0, 2]),
            2,
            Some(&margins),
            4,
            |data, n, w, init| {
                batches.push((n, w, init.unwrap().to_vec()));
                Ok(data.to_vec())
            },
        )
        .unwrap();
        assert_eq!(
            batches,
            [(2, 2, margins[..4].to_vec()), (1, 2, margins[4..].to_vec())]
        );
        assert_eq!(out[..3], [3., 4., 2.]);
        assert_eq!(out[3].to_bits(), (-0.0f32).to_bits());
        assert_eq!(out[4], 1.);
        assert_eq!(out[5].to_bits(), missing.to_bits());
    }

    #[test]
    fn strided_identity_and_empty_projection_preserve_rows() {
        let x = arr2(&[[1., 9., 2.], [3., 8., 4.]]);
        let view = x.slice_axis(Axis(1), Slice::new(0, None, 2));
        let out = predict_rows(view, None, 2, None, 2, |data, _, _, _| Ok(data.to_vec())).unwrap();
        assert_eq!(out, [1., 2., 3., 4.]);
        let out = predict_rows(view, Some(&[]), 1, None, 2, |data, n, w, _| {
            assert!(data.is_empty());
            assert_eq!((n, w), (2, 0));
            Ok(vec![0.; n])
        })
        .unwrap();
        assert_eq!(out, [0., 0.]);
        let empty = Array2::zeros((0, 2));
        predict_rows(empty.view(), Some(&[1]), 1, None, 2, |_, n, w, _| {
            assert_eq!((n, w), (0, 1));
            Ok(Vec::new())
        })
        .unwrap();
    }

    #[test]
    fn invalid_feature_or_margin_fails_before_packing() {
        let x = arr2(&[[1., 2.], [3., 4.]]);
        let never =
            |_: &[f32], _: usize, _: usize, _: Option<&[f32]>| -> anyhow::Result<Vec<f32>> {
                unreachable!()
            };
        assert!(predict_rows(x.view(), Some(&[2]), 1, None, 1, never).is_err());
        assert!(predict_rows(x.view(), Some(&[1]), 2, Some(&[0.; 3]), 1, never).is_err());
    }
}
