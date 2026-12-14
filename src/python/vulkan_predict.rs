//! NumPy and file prediction adapters for the native Vulkan executor.
use super::*;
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
}

fn matrix_data<'a>(matrix: &'a PyReadonlyArray2<'_, f32>) -> PyResult<std::borrow::Cow<'a, [f32]>> {
    if matrix.is_c_contiguous() {
        Ok(std::borrow::Cow::Borrowed(matrix.as_slice()?))
    } else {
        Ok(std::borrow::Cow::Owned(
            matrix.as_array().iter().copied().collect(),
        ))
    }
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
        Self::open_for(py, selector, model, upto, true)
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
        let (rows, width) = (matrix.shape()[0], matrix.shape()[1]);
        let input = matrix.readonly();
        let data = matrix_data(&input)?;
        let result = py
            .detach(|| self.leaves_slice(&data, rows, width, trees))
            .map_err(to_py_err)?;
        PyArray1::from_vec(py, result).reshape([rows, trees])
    }

    pub(super) fn margins(
        &self,
        py: Python<'_>,
        matrix: &Bound<'_, PyArray2<f32>>,
        init: Option<&[f32]>,
    ) -> PyResult<Vec<f32>> {
        let (rows, width) = (matrix.shape()[0], matrix.shape()[1]);
        let input = matrix.readonly();
        let data = matrix_data(&input)?;
        py.detach(|| self.margins_slice(&data, rows, width, init))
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
    init: Option<&[f32]>,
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
        Session::open(py, selector, &model.inner, upto)?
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
            init,
            Some(&session),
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
        let mut margins = session.margins(py, &x, init)?;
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
