"""Rust 扩展的类型声明。用户一般不直接用这一层,走 ferrisboost.train。"""
from os import PathLike
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import NDArray

__version__: str

class CustomObjective:
    """Unweighted derivatives; Rust owns validation, weights and sampling.

    ``kind="scalar"`` calls ``callback(raw_margin, labels)`` with 1D arrays.
    ``kind="multiclass"`` calls it with margins shaped ``(n_rows, n_classes)``
    and 1D labels; derivative arrays have the same 2D shape. ``kind="ranking"``
    calls ``callback(raw_margin, labels, group_ptr)`` with 1D arrays; derivatives
    are per row and group weights are applied by Rust. Inputs are owned snapshots.
    """
    def __init__(
        self,
        name: str,
        callback: Callable[..., tuple[NDArray[np.float32], NDArray[np.float32]]],
        *,
        kind: str = "scalar",
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def kind(self) -> str: ...
    def __copy__(self) -> CustomObjective: ...
    def __deepcopy__(self, memo: Any) -> CustomObjective: ...


class CustomMetric:
    """Batched raw-margin metric executed by the native training loop.

    callback(predictions, labels, sample_weight, group_ptr) returns one finite
    score. Optional arrays are None when absent. Predictions have shape (n,)
    or (n, num_outputs); all arrays are owned snapshots safe to retain.
    The callback must apply any supplied weights itself.
    """
    def __init__(
        self,
        name: str,
        callback: Callable[[NDArray[np.float32], NDArray[np.float32],
                            NDArray[np.float32] | None, NDArray[np.uint32] | None], float],
        *,
        greater_is_better: bool = False,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def greater_is_better(self) -> bool: ...

class Model:
    @property
    def best_iteration(self) -> int | None: ...
    @property
    def best_score(self) -> float | None: ...
    @property
    def num_trees(self) -> int: ...
    @property
    def n_features(self) -> int: ...
    @property
    def feature_names(self) -> list[str]:
        """Feature names; empty for a model trained from positional (numpy) data."""
        ...
    @property
    def objective(self) -> str:
        """XGBoost objective name, for example "binary:logistic"."""
        ...
    @property
    def quantile_alpha(self) -> list[float] | None:
        """The quantile_alpha list of a reg:quantileerror model; None otherwise."""
        ...
    @property
    def num_class(self) -> int:
        """Number of outputs: classes for multiclass models, quantiles for a
        multi-quantile model (several quantile_alpha values); 1 otherwise."""
        ...
    def set_prediction_link(
        self,
        name: str | None = None,
        *,
        callback: Callable[[NDArray[np.float32]], NDArray[np.float32]] | None = None,
    ) -> None:
        """Set a built-in or named prediction transform for a custom objective model.

        Built-ins are ``identity``, ``sigmoid``, ``exp``, and ``softmax``. A
        named callback receives raw margins shaped ``(n,)`` or ``(n, outputs)``
        and must return a C-contiguous float32 array of the same shape.
        """
        ...
    def predict(
        self,
        data: NDArray[np.float32] | str | PathLike[str] | Sequence[str | PathLike[str]] | Any,
        output_margin: bool = False,
        n_trees: int | None = None,
        header: bool = True,
        *,
        predict_threads: int = 0,
        use_gpu: bool = False,
        iteration_range: tuple[int, int] | None = None,
        pred_contribs: bool = False,
        approx_contribs: bool = False,
        pred_interactions: bool = False,
        pred_leaf: bool = False,
        missing: float = ...,
        base_margin: Any = None,
        strict_shape: bool = False,
        device: str | None = None,
    ) -> NDArray[np.float32]:
        """Return ordered float32 predictions from an array or path specs.

        device="cpu" selects CPU scoring. device="cuda" selects CUDA ordinal 0
        and "cuda:N" selects ordinal N, even for a single row or small file batch.
        CUDA SHAP and leaf predictions support ordinal 0. Use device="vulkan" or
        "vulkan:N[,M...]" for scores, margins, leaf indices, exact or approximate
        contributions and exact SHAP interactions. use_gpu=True conflicts with
        CPU and Vulkan.

        base_margin (XGBoost semantics) is a per-row starting raw margin that
        replaces the model's base_score: each row is base_margin plus its leaf
        values, accumulated in tree order. Arrays give shape (n,) ((n,
        num_class) for multiclass); file inputs give the column name (a list of
        num_class names for multiclass) of a column that sits next to the
        features, which requires a model with feature names. It replaces the
        intercept in the bias term of pred_contribs / pred_interactions. pred_leaf ignores
        it. use_gpu=True accepts base_margin too (the device starts each row
        from its margin; results equal the CPU).

        The result is 1-D with shape (n,), except for multiclass models:
        multi:softprob returns (n, num_class) probabilities, multi:softmax
        returns (n,) class indices (as float32), and output_margin=True returns
        (n, num_class) raw margins for either multiclass objective. A model with
        several quantile_alpha values returns (n, n_quantiles), each row sorted
        ascending (output_margin=True gives the unsorted per-quantile scores).

        File inputs accept PathLike, lists, directories, and globs. Pass
        header=False for headerless CSV. All trees are used unless n_trees is
        set; n_trees counts trees, so a multiclass model uses num_class trees
        per boosting round. output_margin=True returns raw scores (before the
        objective's transform). iteration_range=(begin, end) uses the half-open
        range of boosting rounds [begin, end) as XGBoost does (a multiclass round
        is num_class trees); end=0 means up to the last round, an out-of-range
        value raises ValueError, and (0, 0) uses every round. A valid (k, k)
        with k > 0 uses only the starting margin. Do not combine iteration_range
        with n_trees. predict_threads=0 selects auto CPU workers.
        use_gpu=True permits GPU 0 scoring in CUDA builds, with CPU selection
        for batches where GPU overhead is not worthwhile.

        Feature values exactly equal to the largest float32 are rejected, as in
        training (the value is reserved for split boundaries); +/-inf and NaN
        follow the usual rules.

        missing (default NaN) is XGBoost's DMatrix `missing`: feature values
        equal to it are scored exactly like NaN (the missing direction), for
        arrays, DataFrames, tables and file inputs (the file readers apply it
        while streaming). It is not stored in the model, so pass the same value
        used in training; it must be NaN or a finite float32 (+/-inf and the
        reserved f32::MAX are rejected). It also applies to the integer codes of
        categorical columns.

        pandas DataFrames and PyArrow tables are accepted too. For a model
        trained on named columns they are matched to the model's features by
        name (any order; extra columns ignored; a missing one is an error).
        Categorical input is coded by the model's category lists: a feature
        with a list re-codes pandas categories, Arrow and Parquet dictionaries
        and CSV text by value (any order, a subset; an unseen category raises
        ValueError), and a feature with integer categories looks up plain
        integer columns (CSV, Parquet, pandas, Arrow) by value too. A feature
        without a list takes integer values as the codes (CSV, Parquet, pandas
        and Arrow integers, integer categories and dictionaries by their
        values), and pandas string categories and Arrow string dictionaries by
        their codes / indices. A column means the same from a file, pandas or
        Arrow. NumPy input always uses codes. CPU, CUDA and Vulkan support
        prediction with categorical splits.

        strict_shape=True (XGBoost's strict_shape) makes the shape independent
        of the model type: the output-group axis is always present. Scores and
        margins are (n, groups). For multi:softmax, class indices have one
        column and raw margins have num_class columns. Explanations use one
        group per class or quantile, or one for single-output models:
        pred_contribs (n, groups, F + 1),
        pred_interactions (n, groups, F + 1, F + 1) and pred_leaf (n, rounds,
        groups, 1). It reshapes the finished result (a view); pred_leaf needs
        n_trees to be a whole number of rounds.

        Combining explanation modes or using output_margin=True with an
        explanation raises an error. Arrays and files support the same
        tree ranges, missing values, categorical splits and base margins.
        use_gpu=True runs explanations on CUDA device 0. Vulkan requires
        every selected device to support the requested explanation.
        F is the feature count. With strict_shape=False, multiple outputs add
        a group axis after the row axis for contributions and interactions.

        * pred_contribs=True returns exact TreeSHAP values of shape
          (n, F + 1). The last entry is the bias. Values sum to the raw margin.
        * approx_contribs=True with pred_contribs=True selects Saabas
          contributions. Combining it with pred_interactions=True raises an error.
        * pred_interactions=True returns exact SHAP interactions of shape
          (n, F + 1, F + 1). The full result needs n * groups * (F + 1) ** 2
          float32 values in host memory. Vulkan batches rows and raises an
          error if a selected device cannot fit even one row.
        * pred_leaf=True: float32 node index of the leaf reached in each
          tree, shape (n, n_trees).
        """
        ...
    def get_categories(self) -> list[list[str] | list[int] | None] | None:
        """Category names stored in the model, one entry per feature (a list in
        code order, or None for a numeric / integer-coded feature); None when no
        feature has names. DataFrame, Arrow table and Parquet input are re-coded
        by value with these lists."""
        ...
    def get_score(self, importance_type: str = "weight") -> dict[str, float]:
        """Feature importance as in XGBoost's Booster.get_score.

        importance_type is "weight" (split count), "gain", "cover" (averages
        per split), "total_gain" or "total_cover". Features never used in a
        split are omitted; keys are the model's feature names, or "f0",
        "f1", ... when it has none.
        """
        ...
    def predict_to_parquet(
        self,
        data: str | PathLike[str] | Sequence[str | PathLike[str]],
        output_path: str,
        output_margin: bool = False,
        n_trees: int | None = None,
        header: bool = True,
        *,
        predict_threads: int = 0,
        prediction_column: str = "prediction",
        iteration_range: tuple[int, int] | None = None,
        missing: float = ...,
        base_margin: str | Sequence[str] | None = None,
        device: str | None = None,
    ) -> int:
        """Write ordered float32 predictions to Parquet using the selected device.

        The target must not exist. Return the number of rows written. Multiclass
        models and multi-quantile models write columns {prediction_column}_0,
        {prediction_column}_1, ... (multi:softprob, output_margin=True, or one
        column per quantile) or one class-index column (multi:softmax). Every
        output streams in bounded batches. Vulkan reads starting margins with
        each batch. CPU and CUDA read the complete margin columns first.
        missing has the same meaning as in predict. base_margin names the file column(s) holding
        the per-row starting margin (see predict). device defaults to CPU and accepts
        the same explicit CUDA and Vulkan selectors as predict.
        """
        ...
    def save_model(
        self, path: str, quiet: bool | None = None, model_io_threads: int | None = None
    ) -> None:
        """Save XGBoost-compatible JSON using the model's thread setting by default.

        model_io_threads=None inherits the model setting; zero selects auto
        workers. JSON serialization remains serial.
        """
        ...
    @staticmethod
    def load_model(
        path: str, quiet: bool = False, model_io_threads: int = 0,
        ingest_threads: int = 0,
    ) -> Model:
        """Load XGBoost-compatible JSON; zero thread counts select auto workers, while JSON parsing remains serial."""
        ...
    def _survival_score(
        self,
        pred: NDArray[np.float32],
        lower: NDArray[np.float32],
        upper: NDArray[np.float32] | None = ...,
        weight: NDArray[np.float32] | None = ...,
    ) -> float:
        """Negative weighted survival negative log-likelihood for raw margins."""
        ...
    def evals_result(self) -> dict[str, dict[str, list[float]]]: ...

def train_dense(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    params: dict[str, Any],
    evals: Sequence[
        tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32] | None, str]
    ] | None = ...,
    early_stopping_rounds: int | None = ...,
    verbose_eval: int | None = ...,
    callbacks: Sequence[Callable[[int, dict], bool]] | None = ...,
    weight: NDArray[np.float32] | None = ...,
    feature_names: Sequence[str] | None = ...,
    qid: NDArray[np.uint64] | None = ...,
    group: NDArray[np.uint64] | None = ...,
    base_margin: NDArray[np.float32] | None = ...,
    eval_base_margins: Sequence[NDArray[np.float32] | None] | None = ...,
    prior_model: Model | None = ...,
) -> Model:
    """Train a dense model; early stopping needs evals and retains all trained trees.

    Vulkan supports only gpu_math="exact". Fast mode is CUDA-only.
    See ferrisboost.train for the Vulkan requirements of device_quantize=True.

    params["_feature_types"] is an optional list of bools (True = categorical,
    one per feature); ferrisboost.train fills it from feature_types and dtypes.
    """
    ...
def _gpu_work_unit(
    rows: int,
    features: int,
    bins: int,
    nodes: int,
    cached_parents: int,
    tiles: int,
    max_batch: int,
    max_lanes: int,
    workspace_bytes: int,
) -> tuple[int, int, int, int, int]:
    """Return batch size, concurrent tiles, estimated misses, repeated rows and waves."""
    ...
def rank_score(
    metric: str | CustomMetric,
    pred: NDArray[np.float32],
    label: NDArray[np.float32],
    qid: NDArray[np.uint64],
    weight: NDArray[np.float32] | None = ...,
    ndcg_exp_gain: bool = ...,
) -> float:
    """A ranking metric (ndcg, ndcg@k, ndcg@k-, map, map@k, pre@k) with XGBoost's semantics.

    qid gives the query groups (sorted); weight is one value per group.
    """
    ...
def train_file(
    path: Sequence[str],
    label: str | int,
    params: dict[str, Any],
    header: bool = ...,
    evals: Sequence[tuple[str, str]] | None = ...,
    early_stopping_rounds: int | None = ...,
    verbose_eval: int | None = ...,
    callbacks: Sequence[Callable[[int, dict], bool]] | None = ...,
    weight: str | int | None = ...,
    qid: str | int | None = ...,
    base_margin: str | int | Sequence[str] | Sequence[int] | None = ...,
    start_margin: NDArray[np.float32] | None = ...,
    eval_start_margins: Sequence[NDArray[np.float32] | None] | None = ...,
    prior_model: Model | None = ...,
) -> Model:
    """Train from files. Early stopping needs evals and retains all trained trees.

    Vulkan supports only gpu_math="exact". Fast mode is CUDA-only.
    device_quantize=True supports streamed columns
    on compatible Vulkan GPUs at depths 0 through 14. See ferrisboost.train.
    """
    ...


class _VulkanTrainingSession:
    def close(self) -> None: ...
