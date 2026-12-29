//! Local Vulkan discovery, column-block training, dense inference and bounded file prediction.
//!
//! Vulkan supports exact training only. Fast mode is available only on CUDA.
//! `device_quantize = Some(true)` requests exact
//! training with gradient and Hessian quantization on each selected Vulkan adapter
//! at depths 0 through 14. Columns can stream when the row buffers and one
//! working block fit. Custom objectives compute derivatives on the host.

use anyhow::Result;

use crate::backend::vulkan::{gpu, predict as vk_predict, VulkanHist};
use crate::comm::Local;
use crate::explain::{Explainer, Kind};
use crate::source::input;
use crate::types::{GpuMath, GrowPolicy};
use crate::{BlockSource, Callback, EvalSet, Model, TrainConfig};

/// A snapshot of a compute adapter. Indices belong to the current Vulkan loader.
#[derive(Clone, Debug)]
pub struct Device {
    index: usize,
    name: String,
    vendor_id: u32,
    device_type: u32,
}

impl Device {
    /// Vulkan ordinal. Filtering can leave gaps between ordinals.
    pub fn index(&self) -> usize {
        self.index
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn vendor_id(&self) -> u32 {
        self.vendor_id
    }

    /// Numeric VkPhysicalDeviceType, including CPU for software adapters.
    pub fn device_type(&self) -> u32 {
        self.device_type
    }

    /// Select this ordinal for a training call.
    pub fn selector(&self) -> String {
        format!("vulkan:{}", self.index)
    }
}

/// Enumerate compute adapters. Training checks the selected devices against
/// the requested workload when it opens the backend.
pub fn devices() -> Result<Vec<Device>> {
    Ok(gpu::enumerate()?
        .into_iter()
        .map(|info| Device {
            index: info.index,
            name: info.name,
            vendor_id: info.vendor_id,
            device_type: info.kind,
        })
        .collect())
}

/// Train depthwise on one host. Use `"vulkan"` for automatic selection,
/// a [Device::selector] for one adapter or `"vulkan:0,1"` for distinct ordinals.
/// The configuration and its backend are scoped to this fit.
pub fn train(
    selector: &str,
    source: &dyn BlockSource,
    labels: &[f32],
    evals: &[EvalSet<'_>],
    cfg: TrainConfig,
    callbacks: &mut [Box<dyn Callback>],
) -> Result<Model> {
    train_weighted_with_grow_policy(
        selector,
        source,
        labels,
        None,
        evals,
        cfg,
        callbacks,
        GrowPolicy::Depthwise,
    )
}

/// Like [train], with an explicit growth policy and optional row weights
/// (group weights for ranking). The source supplies its existing physical
/// column blocks. The backend determines the effective training budget.
/// CUDA stream, resident-block and histogram batch controls do not tune Vulkan.
#[allow(clippy::too_many_arguments)]
pub fn train_weighted_with_grow_policy(
    selector: &str,
    source: &dyn BlockSource,
    labels: &[f32],
    weights: Option<&[f32]>,
    evals: &[EvalSet<'_>],
    mut cfg: TrainConfig,
    callbacks: &mut [Box<dyn Callback>],
    grow_policy: GrowPolicy,
) -> Result<Model> {
    crate::ensure_input!(
        cfg.histogram_backend.is_none(),
        "Vulkan training requires an unset histogram_backend"
    );
    let rows = source.n_rows();
    let features = source.n_features();
    crate::ensure_input!(
        rows > 0 && rows <= crate::types::RowId::MAX as usize,
        "invalid Vulkan row count {rows}"
    );
    crate::ensure_input!(
        labels.len() == rows,
        "Vulkan training requires one label per row, got {} labels for {rows} rows",
        labels.len()
    );
    crate::ensure_input!(
        features > 0 && features <= crate::types::FeatId::MAX as usize,
        "invalid Vulkan feature count {features}"
    );
    crate::ensure_input!(
        cfg.params.hist_streams.is_none_or(|n| matches!(n, 1 | 2)),
        "hist_streams must be 1 or 2"
    );
    crate::ensure_input!(
        cfg.params
            .hist_nodes_per_batch
            .is_none_or(|n| (1..=32).contains(&n)),
        "hist_nodes_per_batch must be in 1..=32"
    );
    cfg.objective.validate_params()?;
    cfg.validate_custom_objective()?;
    cfg.validate_sampling_method()?;
    crate::ensure_input!(
        cfg.params.gpu_math == GpuMath::Exact,
        "Vulkan supports only gpu_math='exact'. Use CUDA for gpu_math='fast'"
    );
    vk_predict::drain();
    let (backend, budget) =
        VulkanHist::new(selector, cfg.params.max_depth, &cfg.params, rows, features)?;
    cfg.params.gpu_memory_budget = budget;
    cfg.histogram_backend = Some(Box::new(backend));
    crate::train::train_weighted_with_grow_policy(
        source,
        labels,
        weights,
        evals,
        &cfg,
        callbacks,
        &Local,
        grow_policy,
    )
}

// Public Models can be assembled directly. Validate before the recursive CPU
// SHAP preparation, and before handing a child index to a device traversal.
fn validate_batch(
    model: &Model,
    data: &[f32],
    base_margin: Option<&[f32]>,
    kind: Option<Kind>,
) -> Result<usize> {
    let width = model.n_features;
    crate::ensure_input!(
        width > 0 && width <= u32::MAX as usize / 4 && data.len() % width == 0,
        "invalid row-major Vulkan input for {width} features"
    );
    let rows = data.len() / width;
    model.objective.validate_params()?;
    let groups = model.objective.num_outputs();
    let bases = &model.class_base_margins;
    crate::ensure_input!(
        groups > 0
            && groups <= u32::MAX as usize / 4
            && bases.len() == (if groups == 1 { 0 } else { groups })
            && model.trees.len() % groups == 0,
        "inconsistent Vulkan output groups, base margins or tree count"
    );
    if let Some(m) = base_margin {
        crate::ensure_input!(
            rows.checked_mul(groups) == Some(m.len()),
            "base_margin must contain {rows} rows of {groups} values"
        );
    }
    // Validate before base_margin, which asserts the logistic domain.
    model.objective.validate_base_score(model.base_score)?;
    crate::ensure_input!(
        model.base_score.is_finite() && bases.iter().all(|v| v.is_finite()),
        "invalid Vulkan model intercept"
    );
    if let Some(link) = &model.prediction_link {
        crate::ensure_input!(
            model.custom_objective.is_some(),
            "prediction link requires a custom objective"
        );
        link.validate(groups)?;
    }

    let shap = matches!(kind, Some(Kind::Contribs { .. } | Kind::Interactions));
    for (t, tree) in model.trees.iter().enumerate() {
        crate::ensure_input!(!tree.is_empty(), "empty tree {t}");
        let mut seen = vec![false; tree.len()];
        let mut stack = vec![(0usize, 0usize)];
        while let Some((i, depth)) = stack.pop() {
            crate::ensure_input!(i < tree.len(), "invalid child in tree {t}");
            crate::ensure_input!(!seen[i], "cycle or shared child in tree {t}");
            seen[i] = true;
            let n = &tree.nodes[i];
            if shap {
                crate::ensure_input!(
                    depth <= crate::types::MAX_DEPTH_LIMIT as usize,
                    "tree {t} exceeds Vulkan SHAP depth limit"
                );
                crate::ensure_input!(
                    n.sum_hess.is_finite() && n.sum_hess >= 0.0,
                    "invalid SHAP cover in tree {t}"
                );
            }
            if n.is_leaf {
                crate::ensure_input!(
                    n.left == -1 && n.right == -1 && n.cats.is_none() && n.leaf_value.is_finite(),
                    "invalid leaf in tree {t}"
                );
                crate::ensure_input!(
                    kind != Some(Kind::Leaf) || i <= (1 << 24),
                    "leaf index exceeds exact f32 range"
                );
            } else {
                crate::ensure_input!(
                    (n.feat as usize) < width && (n.cats.is_some() || !n.split_cond.is_nan()),
                    "invalid split in tree {t}"
                );
                for child in [n.right, n.left] {
                    crate::ensure_input!(child >= 0, "negative child in tree {t}");
                    stack.push((child as usize, depth + 1));
                }
            }
        }
        crate::ensure_input!(seen.iter().all(|&v| v), "unreachable node in tree {t}");
    }
    Ok(rows)
}

/// Which trees contribute to a prediction. A tree prefix can stop partway
/// through a multi-output round. An iteration always includes every output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TreeSelection {
    /// Use all trees, including trees after the best iteration.
    #[default]
    All,
    /// Use at most this many trees. Zero selects only the starting margins.
    First(usize),
    /// Half-open boosting rounds `[begin, end)`. As in XGBoost, end zero
    /// means through the last round. Equal nonzero endpoints select no trees.
    Iterations { begin: usize, end: usize },
}

impl TreeSelection {
    // Called after validate_batch has checked output groups and tree count.
    fn select(self, model: &Model) -> Result<(std::borrow::Cow<'_, Model>, usize)> {
        use std::borrow::Cow;
        let trees = model.trees.len();
        match self {
            Self::All => Ok((Cow::Borrowed(model), trees)),
            Self::First(n) => Ok((Cow::Borrowed(model), n.min(trees))),
            Self::Iterations { begin, end } => {
                let groups = model.num_outputs();
                let rounds = trees / groups;
                let end = if end == 0 { rounds } else { end };
                crate::ensure_input!(
                    begin <= end && end <= rounds,
                    "invalid iteration_range [{begin}, {end}) for {rounds} rounds"
                );
                if begin == 0 {
                    Ok((Cow::Borrowed(model), end * groups))
                } else {
                    Ok((
                        Cow::Owned(model.slice_rounds(begin, end)),
                        (end - begin) * groups,
                    ))
                }
            }
        }
    }
}

/// Output layout for [predict_selected] and [predict_files]. All results
/// are row-major, with output groups interleaved within each row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Output {
    /// Apply the model link. Softmax class labels take one value per row.
    #[default]
    Scores,
    /// One raw margin per output group.
    Margins,
    /// Leaf indices, contributions or interactions in [explain] order.
    Explain(Kind),
}

impl Output {
    fn kind(self) -> Option<Kind> {
        match self {
            Self::Explain(kind) => Some(kind),
            _ => None,
        }
    }

    fn leaves(self) -> bool {
        self == Self::Explain(Kind::Leaf)
    }
}

// Keep all leases inside a synchronous call. The same session and SHAP
// preparation serve every file batch, even across file boundaries.
enum Predictor<'a> {
    Trees {
        session: vk_predict::Session,
        model: &'a Model,
        leaves: Option<usize>,
        transform: bool,
    },
    Shap {
        session: crate::backend::vulkan::explain::Session,
        explainer: Explainer<'a>,
        kind: Kind,
    },
}

impl<'a> Predictor<'a> {
    fn open(selector: &str, model: &'a Model, trees: usize, output: Output) -> Result<Self> {
        if let Output::Explain(kind @ (Kind::Contribs { .. } | Kind::Interactions)) = output {
            let explainer = Explainer::new(model, trees, kind)?;
            crate::ensure_input!(
                explainer.row_width(kind)? <= u32::MAX as usize / 4,
                "Vulkan SHAP output row exceeds storage buffer limits"
            );
            let session =
                crate::backend::vulkan::explain::Session::open(selector, model, trees, kind)?;
            return Ok(Self::Shap {
                session,
                explainer,
                kind,
            });
        }
        let transform = output == Output::Scores;
        if transform {
            if let Some(crate::PredictionLink::Named(name)) = &model.prediction_link {
                crate::bail_input!(
                    "prediction link {name:?} needs a callback. Request raw margins"
                );
            }
        }
        Ok(Self::Trees {
            session: vk_predict::Session::open(selector, model, trees, output.leaves())?,
            model,
            leaves: output.leaves().then_some(trees),
            transform,
        })
    }

    // Include scratch margins for class predictions in the file batch cap.
    fn width(&self) -> Result<usize> {
        match self {
            Self::Trees { model, leaves, .. } => Ok(leaves.unwrap_or_else(|| model.num_outputs())),
            Self::Shap {
                explainer, kind, ..
            } => explainer.row_width(*kind),
        }
    }

    fn run(&self, data: &[f32], rows: usize, base: Option<&[f32]>) -> Result<Vec<f32>> {
        match self {
            Self::Trees {
                session,
                model,
                leaves,
                transform,
            } => {
                let mut values = session.predict(data, rows, model.n_features, base, *leaves)?;
                if *transform {
                    transform_scores(model, &mut values)?;
                }
                Ok(values)
            }
            Self::Shap {
                session,
                explainer,
                kind,
            } => session.compute(explainer, *kind, data, rows, base),
        }
    }
}

/// Score dense rows with a tree prefix or boosting-round range. The model
/// intercept or supplied base margins are applied once, even to an empty
/// selection. Leaves ignore base margins. A nonzero starting round copies
/// only the selected trees and preserves the original feature indices.
///
/// ```no_run
/// use ferrisboost::vulkan::{predict_selected, Output, TreeSelection};
/// # fn example(model: &ferrisboost::Model, rows: &[f32]) -> anyhow::Result<()> {
/// let range = TreeSelection::Iterations { begin: 1, end: 3 };
/// let margins = predict_selected("vulkan", model, rows, range, Output::Margins, None)?;
/// # Ok(())
/// # }
/// ```
pub fn predict_selected(
    selector: &str,
    model: &Model,
    data: &[f32],
    selection: TreeSelection,
    output: Output,
    base_margin: Option<&[f32]>,
) -> Result<Vec<f32>> {
    let base = if output.leaves() { None } else { base_margin };
    let rows = validate_batch(model, data, base, output.kind())?;
    let (view, trees) = selection.select(model)?;
    let predictor = Predictor::open(selector, &view, trees, output)?;
    predictor.run(data, rows, base)
}

/// Raw margins for all trees, in row-major output-group order. Pass dense
/// rows in model feature order, with NaN for missing values and numeric
/// category codes. Optional row-major base margins replace the intercept.
pub fn predict_margins(
    selector: &str,
    model: &Model,
    data: &[f32],
    base_margin: Option<&[f32]>,
) -> Result<Vec<f32>> {
    predict_selected(
        selector,
        model,
        data,
        TreeSelection::All,
        Output::Margins,
        base_margin,
    )
}

/// Like [predict_margins], with the model's output transform applied on the
/// host. A softmax class prediction returns one class index per row.
pub fn predict(
    selector: &str,
    model: &Model,
    data: &[f32],
    base_margin: Option<&[f32]>,
) -> Result<Vec<f32>> {
    predict_selected(
        selector,
        model,
        data,
        TreeSelection::All,
        Output::Scores,
        base_margin,
    )
}

fn transform_scores(model: &Model, values: &mut Vec<f32>) -> Result<()> {
    let groups = model.num_outputs();
    if let Some(link) = &model.prediction_link {
        link.apply_rows(values, groups)?;
    } else if groups == 1 {
        for v in values.iter_mut() {
            *v = model.objective.transform(*v);
        }
    } else {
        // Avoid depending on a global worker pool inherited across fork.
        let mut labels = 0;
        for start in (0..values.len()).step_by(groups) {
            let row = &mut values[start..start + groups];
            if let Some(class) = model.objective.transform_row(row) {
                values[labels] = class;
                labels += 1;
            }
        }
        if labels != 0 {
            values.truncate(labels);
        }
    }
    Ok(())
}

/// Return one exact f32 leaf node index per tree, in row-major order.
pub fn predict_leaf(selector: &str, model: &Model, data: &[f32]) -> Result<Vec<f32>> {
    explain(selector, model, data, Kind::Leaf, None)
}

/// Explain all trees for the dense input described by [predict_margins].
/// Contributions end with the bias. Interactions are square matrices including
/// bias. Both are ordered by row then output group and limited to the training
/// depth limit. The returned vector holds all rows. Leaves ignore base margins.
pub fn explain(
    selector: &str,
    model: &Model,
    data: &[f32],
    kind: Kind,
    base_margin: Option<&[f32]>,
) -> Result<Vec<f32>> {
    predict_selected(
        selector,
        model,
        data,
        TreeSelection::All,
        Output::Explain(kind),
        base_margin,
    )
}

/// Starting margins for [predict_files]. Leaf output ignores these settings.
#[derive(Clone, Copy, Debug, Default)]
pub enum FileMargins<'a> {
    /// Use the model intercept.
    #[default]
    Model,
    /// Borrow one value per row and output group in resolved file order.
    Values(&'a [f32]),
    /// Read one extra named column per output group in the same pass as
    /// the features. Values must be finite. Feature sentinels do not apply.
    Columns(&'a [String]),
}

/// Streaming inference options. The default reads headered files with one
/// reader and returns transformed scores for the complete ensemble.
#[derive(Clone, Copy, Debug)]
pub struct FileOptions<'a> {
    pub trees: TreeSelection,
    pub output: Output,
    pub base_margin: FileMargins<'a>,
    /// Set false for a positional, headerless CSV. Leave true for Parquet.
    pub header: bool,
    /// Reader concurrency. One minimizes read-ahead.
    pub ingest_threads: usize,
    /// Extra feature value to treat as missing, in addition to nulls and NaN.
    pub missing: f32,
    /// Maximum rows per scoring call and callback, independent of reader batches.
    pub batch_rows: usize,
}

impl Default for FileOptions<'_> {
    fn default() -> Self {
        Self {
            trees: TreeSelection::All,
            output: Output::Scores,
            base_margin: FileMargins::Model,
            header: true,
            ingest_threads: 1,
            missing: f32::NAN,
            batch_rows: 8192,
        }
    }
}

impl FileOptions<'_> {
    pub(crate) fn columns(&self, model: &Model, format: input::InputFormat) -> Result<Vec<String>> {
        use crate::tree::SchemaMode;
        crate::ensure_input!(
            self.batch_rows > 0 && self.ingest_threads > 0,
            "batch_rows and ingest_threads must be positive"
        );
        let mode = model.file_schema_mode().ok_or_else(|| {
            crate::input_err!("file prediction requires a recorded schema or unique feature names")
        })?;
        let named = mode == SchemaMode::Named;
        crate::ensure_input!(
            self.header == (format == input::InputFormat::Parquet || named),
            "header must be false only for positional CSV input"
        );
        let mut names = if named {
            crate::ensure_input!(
                model.feature_names.len() == model.n_features,
                "named prediction requires one name per feature"
            );
            model.feature_names.clone()
        } else {
            Vec::new()
        };
        crate::ensure_input!(
            (model.feature_types.is_empty() || model.feature_types.len() == model.n_features)
                && model
                    .categories
                    .as_ref()
                    .is_none_or(|c| c.n_features() == model.n_features),
            "inconsistent categorical feature metadata"
        );
        match self.base_margin {
            FileMargins::Columns(columns) => {
                crate::ensure_input!(
                    named && columns.len() == model.num_outputs(),
                    "base_margin columns require a named model and one column per output"
                );
                names.extend_from_slice(columns);
            }
            FileMargins::Values(values) => {
                crate::ensure_input!(
                    values.len() % model.num_outputs() == 0,
                    "base_margin must contain complete output groups"
                );
            }
            FileMargins::Model => {}
        }
        let mut unique = std::collections::HashSet::with_capacity(names.len());
        crate::ensure_input!(
            names.iter().all(|name| unique.insert(name.as_str())),
            "feature and base_margin column names must be distinct"
        );
        Ok(names)
    }
}

// Project margin columns after the canonical feature IDs. The reader binds
// their physical positions independently for each file. Split the borrowed
// rows only when extra columns were requested.
pub(crate) fn stream_rows(
    input: &input::ResolvedInput,
    model: &Model,
    names: &[String],
    features: &[usize],
    options: FileOptions<'_>,
    mut consume: impl FnMut(&[f32], usize, Option<&[f32]>) -> Result<()>,
) -> Result<usize> {
    let groups = model.num_outputs();
    let extras = match options.base_margin {
        FileMargins::Columns(cols) => cols.len(),
        _ => 0,
    };
    let width = features.len();
    let stride = width + extras;
    let canonical = model.n_features + extras;
    let mut projection = features.to_vec();
    projection.extend(model.n_features..canonical);
    let mut remaining = match options.base_margin {
        FileMargins::Values(values) => Some(values),
        _ => None,
    };
    let mut x = Vec::new();
    let mut margins = Vec::new();
    let total = crate::source::predict_input::for_each_projected_contiguous_batch(
        input,
        names,
        canonical,
        &projection,
        options.header,
        options.ingest_threads,
        if extras == 0 {
            options.missing
        } else {
            f32::NAN
        },
        &model.feature_types,
        model.categories.as_deref(),
        |data, _| {
            for chunk in data.chunks(options.batch_rows.saturating_mul(stride)) {
                let rows = chunk.len() / stride;
                if extras != 0 {
                    x.clear();
                    margins.clear();
                    for row in chunk.chunks_exact(stride) {
                        x.extend_from_slice(&row[..width]);
                        margins.extend_from_slice(&row[width..]);
                    }
                    if let Some(i) = margins.iter().position(|m| !m.is_finite()) {
                        let name = &names[model.n_features + i % extras];
                        crate::bail_input!("base_margin column {name:?} contains NaN or inf");
                    }
                    crate::source::mask_missing_in_place(&mut x, options.missing);
                    consume(&x, rows, Some(&margins))?;
                } else {
                    let base = if let Some(values) = remaining {
                        let n = rows
                            .checked_mul(groups)
                            .ok_or_else(|| crate::input_err!("base_margin size overflow"))?;
                        crate::ensure_input!(values.len() >= n, "base_margin has too few rows");
                        let (batch, rest) = values.split_at(n);
                        remaining = Some(rest);
                        Some(batch)
                    } else {
                        None
                    };
                    consume(chunk, rows, base)?;
                }
            }
            Ok(())
        },
    )?;
    crate::ensure_input!(
        remaining.is_none_or(|values| values.is_empty()),
        "base_margin has too many rows"
    );
    Ok(total)
}

/// Stream CSV, gzip CSV or Parquet predictions in the sorted, deduplicated
/// order of [crate::source::input::resolve]. Paths, directories and globs
/// are accepted. Named models bind by name. Positional models require the
/// exact feature count. The original schema is checked even when the reader
/// projects only features used by the model.
///
/// The callback borrows `(row_count, flat_values)` for one batch. The return
/// value counts input rows, including when zero trees yield no leaf indices.
/// One Vulkan session is reused. Reader batches have their own bounded
/// read-ahead. Scoring batches are capped at `batch_rows` and approximately
/// 16 MiB of output, with at least one row if it fits the device. Results
/// are never collected across batches. Errors stop delivery immediately.
/// Earlier callbacks may already have run, including for a late schema error
/// or an overlong margin slice.
///
/// ```no_run
/// use ferrisboost::vulkan::{predict_files, FileOptions, TreeSelection};
/// # fn example(model: &ferrisboost::Model) -> anyhow::Result<()> {
/// let options = FileOptions {
///     trees: TreeSelection::First(50),
///     batch_rows: 512,
///     ..Default::default()
/// };
/// let rows = predict_files("vulkan", model, &["data/*.parquet".into()], options,
///     |count, values| {
///         println!("{count} rows, {} predictions", values.len());
///         Ok(())
///     })?;
/// # Ok(())
/// # }
/// ```
pub fn predict_files(
    selector: &str,
    model: &Model,
    paths: &[String],
    mut options: FileOptions<'_>,
    mut emit: impl FnMut(usize, &[f32]) -> Result<()>,
) -> Result<usize> {
    validate_batch(model, &[], None, options.output.kind())?;
    let (view, trees) = options.trees.select(model)?;
    if options.output.leaves() {
        options.base_margin = FileMargins::Model;
    }
    let input = input::resolve(paths)?;
    let names = options.columns(model, input.format)?;
    // SHAP indexes the full canonical feature axis, including unused features.
    let compact;
    let all;
    let (scoring_model, features) = match options.output {
        Output::Explain(Kind::Contribs { .. } | Kind::Interactions) => {
            all = (0..model.n_features).collect::<Vec<_>>();
            (view.as_ref(), all.as_slice())
        }
        _ => {
            compact = crate::inference::CompactInferenceModel::new(&view)?;
            (compact.model(), compact.canonical_features())
        }
    };
    let predictor = Predictor::open(selector, scoring_model, trees, options.output)?;
    let limit = (4 * 1024 * 1024 / predictor.width()?.max(1)).max(1);
    options.batch_rows = options.batch_rows.min(limit);
    stream_rows(
        &input,
        model,
        &names,
        features,
        options,
        |data, rows, base| {
            let values = predictor.run(data, rows, base)?;
            emit(rows, &values)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Objective, TrainParams};
    use crate::DenseSource;

    fn fixture() -> Model {
        let mut tree = crate::tree::Tree::default();
        tree.push_leaf(0.0, 4.0);
        tree.split_leaf(0, 0, 0.5, true, 1.0, -0.25, 2.0, 0.5, 2.0);
        let mut cat = tree.clone();
        cat.nodes[0].feat = 1;
        cat.nodes[0].cats = Some(vec![2].into_boxed_slice());
        Model {
            trees: vec![tree, cat],
            objective: Objective::Softprob { num_class: 2 },
            class_base_margins: vec![0.125, -0.125],
            base_score: 0.5,
            n_features: 2,
            best_iteration: None,
            best_score: None,
            feature_names: vec![],
            schema_mode: None,
            scale_pos_weight: 1.0,
            feature_types: vec![false, true],
            rank_bias: None,
            categories: None,
            custom_objective: None,
            prediction_link: None,
        }
    }

    #[test]
    fn malformed_models_and_shapes_are_rejected_before_open() {
        let model = fixture();
        let row = [0.0, 1.0];
        let reject = |m: &Model| {
            let err = predict_leaf("vulkan", m, &row).unwrap_err();
            assert!(crate::error::is_input_error(&err));
            let err = explain("vulkan", m, &row, Kind::Interactions, None).unwrap_err();
            assert!(crate::error::is_input_error(&err));
        };
        for child in [-1, 0, 2, 3] {
            let mut bad = fixture();
            bad.trees[0].nodes[0].left = child;
            reject(&bad);
        }
        let mut bad = fixture();
        bad.trees[0].nodes[0].feat = 2;
        reject(&bad);
        let mut bad = fixture();
        bad.trees[0].push_leaf(1.0, 1.0);
        reject(&bad);
        let mut bad = fixture();
        bad.trees[0].nodes.clear();
        reject(&bad);
        let mut bad = fixture();
        bad.class_base_margins.pop();
        reject(&bad);
        let mut bad = fixture();
        bad.trees.pop();
        reject(&bad);
        let mut bad = fixture();
        bad.objective = Objective::Logistic;
        bad.class_base_margins.clear();
        bad.base_score = 2.0;
        reject(&bad);
        let mut bad = fixture();
        bad.n_features = 0;
        reject(&bad);
        let mut bad = fixture();
        bad.n_features = usize::MAX;
        reject(&bad);
        let mut bad = fixture();
        bad.trees[1].nodes[1].sum_hess = f32::NAN;
        let err = explain("vulkan", &bad, &row, Kind::Interactions, None).unwrap_err();
        assert!(crate::error::is_input_error(&err));
        let mut wide = fixture();
        wide.n_features = 65_536;
        let err = explain("vulkan", &wide, &[], Kind::Interactions, None).unwrap_err();
        assert!(err.to_string().contains("overflow") || err.to_string().contains("buffer limits"));
        assert!(validate_batch(&model, &[1.0], None, None).is_err());
        assert!(validate_batch(&model, &row, Some(&[0.0]), None).is_err());
        assert_eq!(validate_batch(&model, &[], None, None).unwrap(), 0);
    }

    #[test]
    fn shap_checks_depth_before_recursive_preparation() {
        let mut model = fixture();
        let mut i = 1;
        for _ in 1..crate::types::MAX_DEPTH_LIMIT {
            i = model.trees[0]
                .split_leaf(i, 0, 0.0, false, 1.0, 0.0, 1.0, 0.0, 1.0)
                .0;
        }
        let kind = Kind::Contribs { approx: true };
        assert!(validate_batch(&model, &[], None, Some(kind)).is_ok());
        model.trees[0].split_leaf(i, 0, 0.0, false, 1.0, 0.0, 1.0, 0.0, 1.0);
        let err = explain("vulkan", &model, &[], kind, None).unwrap_err();
        assert!(err.to_string().contains("depth limit"));
    }

    #[test]
    #[ignore = "requires a Vulkan compute adapter"]
    fn scalar_margins_survive_batch_changes_and_cached_reopen() -> Result<()> {
        let selector = devices()?
            .first()
            .ok_or_else(|| anyhow::anyhow!("no Vulkan compute adapter"))?
            .selector();
        let mut model = fixture();
        model.objective = Objective::Logistic;
        model.class_base_margins.clear();

        let patterns = [[0.0, 1.0], [1.0, 0.0], [f32::NAN, f32::NAN]];
        let data: Vec<f32> = patterns.into_iter().cycle().take(129).flatten().collect();
        let explicit: Vec<f32> = (0..130).map(|i| (i as f32 - 32.0) / 32.0).collect();

        for base_score in [0.25, 0.75] {
            model.base_score = base_score;
            let session = vk_predict::Session::open(&selector, &model, model.trees.len(), false)?;

            // Repeated shapes reuse params, but per-row margins must still change.
            let batches = [
                (129, None),
                (129, None),
                (129, Some(&explicit[..129])),
                (129, Some(&explicit[1..])),
                (65, None),
                (1, Some(&explicit[..1])),
                (129, None),
            ];
            for (batch, (rows, init)) in batches.into_iter().enumerate() {
                let width = model.n_features;
                let input = &data[..rows * width];
                let actual = session.predict(input, rows, width, init, None)?;
                assert_eq!(actual.len(), rows);

                for (i, row) in input.chunks_exact(width).enumerate() {
                    let expected = match init {
                        Some(values) => model
                            .trees
                            .iter()
                            .fold(values[i], |margin, tree| margin + tree.leaf_value(row)),
                        None => model.predict_margin(row),
                    };
                    assert_eq!(
                        actual[i].to_bits(),
                        expected.to_bits(),
                        "base_score={base_score} batch={batch} rows={rows} row={i} explicit={}",
                        init.is_some(),
                    );
                }
            }

            // Return the backend to the idle cache before changing only the intercept.
            drop(session);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a Vulkan compute adapter"]
    fn dense_inference_matches_cpu() -> Result<()> {
        let selector = devices()?
            .first()
            .ok_or_else(|| anyhow::anyhow!("no Vulkan compute adapter"))?
            .selector();
        let mut model = fixture();
        let data = [0.0, 1.0, 1.0, 0.0, f32::NAN, f32::NAN];
        let base = [0.25, 0.5, -0.5, 0.25, 0.0, 1.0];
        for objective in [
            Objective::Softprob { num_class: 2 },
            Objective::Softmax { num_class: 2 },
            Objective::Logistic,
        ] {
            model.objective = objective;
            let k = objective.num_outputs();
            if k == 1 {
                model.class_base_margins.clear();
            }
            let mut margins = Vec::new();
            let mut scores = Vec::new();
            let mut replaced = base[..3 * k].to_vec();
            for (i, row) in data.chunks_exact(2).enumerate() {
                margins.extend(model.predict_margins_upto(row, model.trees.len()));
                scores.extend(model.try_predict_row(row)?);
                for (t, tree) in model.trees.iter().enumerate() {
                    replaced[i * k + t % k] += tree.leaf_value(row);
                }
            }
            assert_eq!(predict_margins(&selector, &model, &data, None)?, margins);
            assert_eq!(predict(&selector, &model, &data, None)?, scores);
            let init = Some(&base[..3 * k]);
            assert_eq!(predict_margins(&selector, &model, &data, init)?, replaced);
            for kind in [
                Kind::Leaf,
                Kind::Contribs { approx: false },
                Kind::Contribs { approx: true },
                Kind::Interactions,
            ] {
                let ex = Explainer::new(&model, model.trees.len(), kind)?;
                for margin in [None, init] {
                    let cpu = ex.compute_with_margin(kind, &data, 3, 1, &mut None, margin)?;
                    let vk = explain(&selector, &model, &data, kind, margin)?;
                    assert_eq!(vk, cpu, "{objective:?} {kind:?}");
                }
            }
        }
        Ok(())
    }

    fn two_rounds() -> Model {
        let mut model = fixture();
        model.trees.extend_from_within(..);
        model.trees[2].nodes[1].leaf_value = 0.75;
        model.trees[3].nodes[2].leaf_value = -0.5;
        model.feature_names = vec!["x".into(), "cat".into()];
        model
    }

    #[test]
    fn prefixes_and_iteration_ranges_count_different_units() -> Result<()> {
        use TreeSelection::{First, Iterations};
        let model = two_rounds();
        assert_eq!(First(1).select(&model)?.1, 1);
        assert_eq!(First(usize::MAX).select(&model)?.1, 4);
        assert_eq!(First(0).select(&model)?.1, 0);
        assert_eq!(Iterations { begin: 0, end: 0 }.select(&model)?.1, 4);
        assert_eq!(Iterations { begin: 0, end: 1 }.select(&model)?.1, 2);
        let (tail, count) = Iterations { begin: 1, end: 0 }.select(&model)?;
        assert_eq!(count, 2);
        assert_eq!(tail.class_base_margins, model.class_base_margins);
        assert_eq!(tail.trees[0].nodes[1].leaf_value, 0.75);
        let (empty, count) = Iterations { begin: 1, end: 1 }.select(&model)?;
        assert_eq!(count, 0);
        assert!(empty.trees.is_empty());
        for (begin, end) in [(2, 1), (0, 3), (usize::MAX, 0), (0, usize::MAX)] {
            let err = predict_selected(
                "vulkan",
                &model,
                &[0.0, 1.0],
                Iterations { begin, end },
                Output::Margins,
                None,
            )
            .unwrap_err();
            assert!(crate::error::is_input_error(&err));
            assert!(err.to_string().contains("iteration_range"));
        }
        Ok(())
    }

    #[test]
    fn file_schema_and_limits_are_checked_before_scoring() {
        use input::InputFormat::{Csv, Parquet};
        let mut model = fixture();
        let mut opts = FileOptions::default();
        assert!(opts.columns(&model, Csv).is_err());
        model.schema_mode = Some(crate::tree::SchemaMode::Positional);
        assert!(opts.columns(&model, Csv).is_err());
        assert!(opts.columns(&model, Parquet).unwrap().is_empty());
        opts.header = false;
        assert!(opts.columns(&model, Csv).unwrap().is_empty());
        assert!(opts.columns(&model, Parquet).is_err());
        let named = two_rounds();
        assert!(opts.columns(&named, Csv).is_err());
        opts.header = true;
        let columns = ["x".to_owned(), "m1".to_owned()];
        opts.base_margin = FileMargins::Columns(&columns);
        assert!(opts.columns(&named, Csv).is_err());
        opts.base_margin = FileMargins::Columns(&columns[1..]);
        assert!(opts.columns(&named, Csv).is_err());
        opts.base_margin = FileMargins::Model;
        opts.batch_rows = 0;
        assert!(opts.columns(&named, Csv).is_err());
    }

    fn with_fixture_dir(test: impl FnOnce(&std::path::Path) -> Result<()>) -> Result<()> {
        use std::fs;
        let dir = std::env::temp_dir().join(format!(
            "ferrisboost-vulkan-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&dir)?;
        let result = test(&dir);
        fs::remove_dir(dir)?;
        result
    }

    // Two physical orders, an unrelated column and a feature sentinel
    // that is also a valid margin. Reverse and repeat paths at resolution.
    fn with_csv_files(test: impl FnOnce(&[String]) -> Result<()>) -> Result<()> {
        use std::fs;
        with_fixture_dir(|dir| {
            let a = dir.join("a.csv");
            let b = dir.join("b.csv");
            fs::write(
                &a,
                "cat,m1,x,m0,extra\n1,2,0,1,8\n0,4,-99,-99,9\n1,6,1,5,0\n",
            )?;
            fs::write(&b, "m0,x,cat,m1\n7,0,0,8\n")?;
            let paths = [&b, &a, &b].map(|p| p.to_string_lossy().into_owned());
            let result = test(&paths);
            fs::remove_file(a)?;
            fs::remove_file(b)?;
            result
        })
    }

    #[test]
    fn parquet_projection_reorders_features_and_margins() -> Result<()> {
        use arrow::array::{ArrayRef, Float32Array};
        use arrow::record_batch::RecordBatch;
        use parquet::arrow::ArrowWriter;
        use std::sync::Arc;

        with_fixture_dir(|dir| {
            let path = dir.join("rows.parquet");
            let column = |v: Vec<f32>| -> ArrayRef { Arc::new(Float32Array::from(v)) };
            let batch = RecordBatch::try_from_iter([
                ("m1", column(vec![2.0, 4.0])),
                ("cat", column(vec![0.0, 1.0])),
                ("x", column(vec![7.0, 8.0])),
                ("m0", column(vec![1.0, 3.0])),
            ])?;
            let mut writer =
                ArrowWriter::try_new(std::fs::File::create(&path)?, batch.schema(), None)?;
            writer.write(&batch)?;
            writer.close()?;

            let input = input::resolve(&[path.to_string_lossy().into_owned()])?;
            let model = two_rounds();
            let columns = ["m0".into(), "m1".into()];
            let opts = FileOptions {
                batch_rows: 1,
                base_margin: FileMargins::Columns(&columns),
                ..Default::default()
            };
            let names = opts.columns(&model, input.format)?;
            let mut i = 0;
            let result = stream_rows(&input, &model, &names, &[0, 1], opts, |x, n, margins| {
                assert_eq!(n, 1);
                assert_eq!(x, &[[7.0, 0.0], [8.0, 1.0]][i]);
                assert_eq!(margins.unwrap(), &[[1.0, 2.0], [3.0, 4.0]][i]);
                i += 1;
                Ok(())
            });
            std::fs::remove_file(path)?;
            assert_eq!(result?, 2);
            assert_eq!(i, 2);
            Ok(())
        })
    }
    #[test]
    fn streamed_projection_preserves_order_margins_and_callback_errors() -> Result<()> {
        with_csv_files(|paths| {
            let input = input::resolve(paths)?;
            let model = two_rounds();
            let columns = ["m0".into(), "m1".into()];
            let base = [1.0, 2.0, -99.0, 4.0, 5.0, 6.0, 7.0, 8.0];
            for source in [FileMargins::Columns(&columns), FileMargins::Values(&base)] {
                let opts = FileOptions {
                    batch_rows: 2,
                    missing: -99.0,
                    base_margin: source,
                    ..Default::default()
                };
                let names = opts.columns(&model, input.format)?;
                let mut x = Vec::new();
                let mut seen = Vec::new();
                let count = stream_rows(&input, &model, &names, &[0], opts, |batch, n, init| {
                    assert!((1..=2).contains(&n));
                    assert_eq!(batch.len(), n);
                    x.extend_from_slice(batch);
                    seen.extend_from_slice(init.unwrap());
                    Ok(())
                })?;
                assert_eq!(count, 4);
                assert_eq!(seen, base);
                assert!(x[1].is_nan());
                assert_eq!([x[0], x[2], x[3]], [0.0, 1.0, 0.0]);
            }
            for values in [&base[..6], &[0.0; 10][..]] {
                let opts = FileOptions {
                    base_margin: FileMargins::Values(values),
                    ..Default::default()
                };
                let names = opts.columns(&model, input.format)?;
                let err =
                    stream_rows(&input, &model, &names, &[0], opts, |_, _, _| Ok(())).unwrap_err();
                assert!(err.to_string().contains("base_margin"));
            }
            let opts = FileOptions::default();
            let names = opts.columns(&model, input.format)?;
            let single = input::resolve(&paths[..1])?;
            let mut calls = 0;
            let err = stream_rows(&single, &model, &names, &[0], opts, |_, _, _| {
                calls += 1;
                anyhow::bail!("sink stopped")
            })
            .unwrap_err();
            assert_eq!(calls, 1);
            assert_eq!(err.to_string(), "sink stopped");
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires a Vulkan compute adapter"]
    fn selected_file_batches_match_dense_and_cpu() -> Result<()> {
        let selector = devices()?
            .first()
            .ok_or_else(|| anyhow::anyhow!("no Vulkan compute adapter"))?
            .selector();
        with_csv_files(|paths| {
            let model = two_rounds();
            let columns = ["m0".into(), "m1".into()];
            let x = [0.0, 1.0, f32::NAN, 0.0, 1.0, 1.0, 0.0, 0.0];
            let base = [1.0, 2.0, -99.0, 4.0, 5.0, 6.0, 7.0, 8.0];
            for trees in [
                TreeSelection::First(1),
                TreeSelection::Iterations { begin: 1, end: 0 },
                TreeSelection::First(0),
            ] {
                let (view, count) = trees.select(&model)?;
                let mut expected = base.to_vec();
                for (row, values) in x.chunks_exact(2).zip(expected.chunks_exact_mut(2)) {
                    for (i, tree) in view.trees[..count].iter().enumerate() {
                        values[i % 2] += tree.leaf_value(row);
                    }
                }
                for output in [
                    Output::Margins,
                    Output::Scores,
                    Output::Explain(Kind::Leaf),
                    Output::Explain(Kind::Contribs { approx: false }),
                    Output::Explain(Kind::Interactions),
                ] {
                    let dense =
                        predict_selected(&selector, &model, &x, trees, output, Some(&base))?;
                    if output == Output::Margins {
                        assert_eq!(dense, expected);
                    }
                    let opts = FileOptions {
                        trees,
                        output,
                        batch_rows: 2,
                        missing: -99.0,
                        base_margin: FileMargins::Columns(&columns),
                        ..Default::default()
                    };
                    let mut actual = Vec::new();
                    let n = predict_files(&selector, &model, paths, opts, |rows, values| {
                        assert!((1..=2).contains(&rows));
                        actual.extend_from_slice(values);
                        Ok(())
                    })?;
                    assert_eq!(n, 4);
                    assert_eq!(actual, dense);
                }
            }
            Ok(())
        })
    }

    fn config() -> TrainConfig {
        TrainConfig::new(
            TrainParams {
                n_rounds: 3,
                max_depth: 2,
                max_bin: 8,
                cols_per_block: 1,
                nthread: 1,
                ..TrainParams::default()
            },
            Objective::SquaredError,
        )
    }

    #[test]
    fn invalid_requests_fail_before_device_discovery() {
        let source = DenseSource::from_row_major(&[0.0, 1.0], 2, 1, 8, 1);
        let err = train("vulkan", &source, &[1.0], &[], config(), &mut []).unwrap_err();
        assert!(crate::error::is_input_error(&err));
        assert!(err.to_string().contains("one label per row"));

        let mut cfg = config();
        cfg.params.gpu_math = GpuMath::Fast;
        let err = train("vulkan", &source, &[0.0, 1.0], &[], cfg, &mut []).unwrap_err();
        assert!(crate::error::is_input_error(&err));
        assert!(err.to_string().contains("gpu_math"));
    }

    #[test]
    #[ignore = "requires a Vulkan compute adapter"]
    fn local_weighted_training_matches_cpu() -> Result<()> {
        let selector = devices()?
            .first()
            .ok_or_else(|| anyhow::anyhow!("no Vulkan compute adapter"))?
            .selector();
        let labels: Vec<_> = (0..64).map(|i| (i % 8) as f32).collect();
        let mut data = Vec::new();
        for (i, &y) in labels.iter().enumerate() {
            data.extend([y, (i / 8) as f32]);
        }
        let source = DenseSource::from_row_major(&data, labels.len(), 2, 8, 1);
        let weights: Vec<_> = (0..64).map(|i| 1.0 + (i % 3) as f32).collect();
        let cpu = crate::train::train_weighted(
            &source,
            &labels,
            Some(&weights),
            &[],
            &config(),
            &mut [],
            &Local,
        )?;
        let vk = train_weighted_with_grow_policy(
            &selector,
            &source,
            &labels,
            Some(&weights),
            &[],
            config(),
            &mut [],
            GrowPolicy::Depthwise,
        )?;
        assert_eq!(vk.to_xgboost_json()?, cpu.to_xgboost_json()?);
        Ok(())
    }
}
