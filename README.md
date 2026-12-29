# FerrisBoost

FerrisBoost is a Rust-backed gradient-boosted tree library for large tabular
datasets. Train directly from files or in-memory data with a Python API
that uses familiar XGBoost parameter names.

FerrisBoost 0.2.1.post1 supports CPU, NVIDIA CUDA and **experimental Vulkan**
training and prediction. See the [Python API How-To](https://github.com/mdai001/FerrisBoost/blob/develop/documents/howto.md)
for available devices and supported features.

FerrisBoost is an independent Apache 2.0 project. It can exchange compatible
`gbtree` JSON models with XGBoost without requiring the XGBoost runtime.
Training semantics can differ by objective. FerrisBoost is unaffiliated with
XGBoost and its maintainers.

## Why FerrisBoost

- **No DMatrix required.** Train directly from Parquet, CSV or CSV.gz without building a `DMatrix` or `QuantileDMatrix`. Skipping this step can reduce peak host memory and setup time. See the [benchmark results](#performance-vs-xgboost).
- **Column-first streaming GPU training.** CUDA and Vulkan can train on datasets larger than GPU memory. FerrisBoost keeps column blocks on the GPU as memory allows and streams the rest as needed. Each selected GPU must have room for at least one column block and its working buffers.
- **Optimized for wide tables.** For datasets with hundreds or thousands of features, FerrisBoost processes columns in blocks to improve cache locality and limit GPU memory use during training.
- **[XGBoost model compatibility](#xgboost-interchange).** Import and export compatible XGBoost `gbtree` JSON models, continue training from existing models, and run predictions without the XGBoost runtime.
- **[GPU acceleration without CUDA](#vulkan-training-and-prediction).** Experimental Vulkan support lets you train and predict on compatible AMD, Intel and NVIDIA GPUs on Linux and Windows. You can combine GPUs from different vendors on one machine.
- **Native Rust data processing.** Rust reads and quantizes file data directly, reducing intermediate copies and Python overhead. You can also train from pandas, PyArrow or NumPy. For repeated training, reuse the [Parquet training cache](#multi-file-training).

## Performance vs XGBoost

**XGBoost CUDA = 1.0×** for each metric. We tested the FerrisBoost 0.2.1 Linux wheel.
Each range spans HIGGS and Epsilon, with two runs per dataset. We divided
each FerrisBoost measurement by the median of two XGBoost 3.4.1 CUDA
runs on the same dataset. Lower time and memory ratios are better.

**Vulkan stability testing is ongoing. Vulkan results are preliminary.**

| GPU backend | Setup | Training | Setup + training | Peak host RAM | Active VRAM |
|---|---:|---:|---:|---:|---:|
| CUDA Exact | 0.24–0.56× | 0.44–1.61× | 0.31–1.06× | 0.26–0.50× | 0.65–0.98× |
| CUDA Fast | 0.24–0.51× | 0.42–0.58× | 0.30–0.54× | 0.27–0.39× | 0.67–0.95× |
| Vulkan Exact (in development) | 0.26–0.53× | 0.44–0.56× | 0.31–0.54× | 0.27–0.48× | 0.58–0.72× |

### GPU training modes

- **CUDA Exact** (`device="cuda"`, `gpu_math="exact"`) is the default CUDA mode. Given the same data and settings, its model matches the FerrisBoost CPU model byte for byte.
- **CUDA Fast** (`device="cuda"`, `gpu_math="fast"`) prioritizes training speed for supported objectives. Training is deterministic, but the model may differ from the FerrisBoost CPU model at the byte level.
- **Vulkan Exact** (`device="vulkan"`, `gpu_math="exact"`) is the only Vulkan training mode. This experimental backend runs on compatible AMD, Intel and NVIDIA GPUs without CUDA.

In these benchmarks, CUDA Exact and Vulkan Exact produced identical models and held-out predictions.
Held-out accuracy was **0.999–1.004×** that of XGBoost CUDA.

Both benchmarks used the same Parquet splits, 500 rounds, depth 6 and
255 bins. Setup covers data preparation, including matrix creation for XGBoost.
Training includes deferred GPU initialization and excludes setup and prediction.

**Vulkan Fast** did not deliver consistent speedups. Vulkan training supports Exact mode only.

## Install

Install the portable wheel from [PyPI](https://pypi.org/project/ferrisboost/). Wheels support CPython 3.9 or later on x86-64 Linux (glibc 2.34 or later) and x86-64 Windows.

```bash
pip install ferrisboost
```

These examples target FerrisBoost 0.2.1.post1, which requires NumPy 1.22 or later.
NumPy 2.x is supported.
On CPUs that support x86-64-v3, you can choose the optimized distribution
instead. Both packages provide the same `ferrisboost` import and model format.
Install only one of them in each environment.

```bash
pip install ferrisboost-v3
```

### GPU requirements

The `ferrisboost` and `ferrisboost-v3` wheels include both GPU backends.
Choose the backend with `device`. CPU is the default and needs no GPU driver.

| Backend | Compatible hardware | Required software on Linux or Windows |
|---|---|---|
| CUDA | NVIDIA GPU with [compute capability](https://developer.nvidia.com/cuda/gpus) 7.5 or higher | NVIDIA driver compatible with CUDA 12.0. [Minimum driver versions](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-toolkit-release-notes/index.html) are 525.60.13 on Linux and 527.41 on Windows. |
| Vulkan (experimental) | Compatible discrete or integrated GPUs, including AMD, Intel and NVIDIA | Vulkan 1.1 or newer loader and a driver that supports Vulkan 1.1 or newer with compute on each selected GPU. |

**Vulkan works without CUDA.** You do not need the CUDA Toolkit, a separate
CUDA runtime or Python Vulkan bindings. For CUDA, the wheels also work
without a local CUDA Toolkit.

See [Install and check GPU drivers](https://github.com/mdai001/FerrisBoost/blob/develop/documents/howto.md#install-and-check-gpu-drivers)
for Windows downloads, Linux packages and verification steps. Use
`fb.list_gpus()` to find local devices. Compatibility depends on the GPU,
driver and available memory. AMD and NVIDIA have been tested together
on Windows. Intel hardware remains unverified for this release.

### Install from source

FerrisBoost requires Python 3.9+ and Rust 1.88 or newer when installing from source:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip "maturin>=1.16,<2"

# Python build without CUDA:
maturin develop --release

# Build with CUDA support:
maturin develop --release --features "cuda,python,pyo3/extension-module"
```

Both builds include [Vulkan training and prediction](https://github.com/mdai001/FerrisBoost/blob/develop/documents/howto.md#vulkan-training-and-gpu-prediction).
To use Vulkan, install the system Vulkan loader and a compatible driver for
each selected GPU. No Python Vulkan bindings or installation extras are required.

## Quick start

### File-first training & prediction

Pass file paths directly to `fb.train()` and `model.predict()`. There is no need to load the tables into Python first.

```python
import ferrisboost as fb

# Train directly from a Parquet file:
model = fb.train(
    {
        "objective": "reg:squarederror",
        "max_depth": 8,
        "nthread": 0,
    },
    "train.parquet",
    label="target",
    num_boost_round=200,
)

# Predict returns a NumPy float32 array. Probabilities and margins for
# multiclass models and multi-quantile predictions have one column per output.
prediction = model.predict("test.parquet", predict_threads=0)
model.save_model("model.json")
```

Train on one CUDA GPU:

```python
# Enable GPU training on a selected device with device="cuda" (or "cuda:0", "cuda:1"):
model = fb.train(
    {
        "objective": "reg:squarederror",
        "device": "cuda",
        "max_depth": 8,
    },
    "train.parquet",
    label="target",
    num_boost_round=200,
)
```

- **`device`** selects one CUDA GPU with `"cuda"` or `"cuda:N"`.
- **`gpu_memory_budget`** sets the training budget in bytes. By default, CUDA uses available GPU memory with safety headroom.
- **`colsample_bytree`** selects a deterministic subset of features for each tree.
- **`gpu_math`** defaults to `"exact"` on CUDA and Vulkan. Only CUDA supports `"fast"` for eligible objectives. See [GPU training modes](#gpu-training-modes).
- **`grow_policy`**: `depthwise` is the default. `lossguide` splits the highest-gain eligible leaf, and `symmetric` applies one shared split per level. [Tree growth parameters](https://github.com/mdai001/FerrisBoost/blob/develop/documents/howto.md#tree-growth-and-feature-interactions).
- **`nthread`**: `0` selects available physical CPU parallelism.
- **Prediction CPU threads**: `model.predict(..., predict_threads=0)` uses process-aware automatic CPU parallelism independently of training `nthread`; a positive value overrides it.
- **CUDA prediction** with `model.predict(..., use_gpu=True)` lets FerrisBoost keep small or transfer-heavy batches on CPU.

**Automatic GPU planning.** FerrisBoost adapts CUDA and Vulkan training to
the dataset and available GPU memory. Leave the defaults in place or set
`gpu_memory_budget` to limit training buffers per GPU. Driver allocations
can raise total GPU memory use above this budget. See the
[GPU options](https://github.com/mdai001/FerrisBoost/blob/develop/documents/howto.md#train-on-gpu).

### Vulkan training and prediction

Use `device="vulkan"` to train and predict without CUDA. Check the
[GPU requirements](#gpu-requirements) before selecting a device.

Call `fb.list_gpus()` to see GPUs visible to CUDA or Vulkan. Each entry
contains a name and the selectors available for that GPU, for example
`"cuda:0"` and `"vulkan:1"`. A missing selector is `None`.
Use `fb.vulkan_devices()` for the Vulkan adapter indices and types.

The `"vulkan"` selector prefers a discrete GPU. Otherwise it selects the
first compatible compute adapter, which can be a software device. To choose
a GPU explicitly, use a `"vulkan:N"` selector from `fb.list_gpus()`. You can
combine GPUs from different vendors on the same host with a selector such
as `"vulkan:0,1"`. CUDA and Vulkan indices can differ.

```python
import ferrisboost as fb

for gpu in fb.list_gpus():
    print(gpu["name"], gpu["cuda"], gpu["vulkan"])

device = "vulkan"
model = fb.train(
    {"device": device, "objective": "binary:logistic"},
    "train.parquet", label="target", num_boost_round=100,
)
scores = model.predict("test.parquet", device=device)
```

`Model.predict()` and `Model.predict_to_parquet()` default to CPU even after
GPU training. Pass `device` to select Vulkan. Scikit-learn estimators use
their configured device for `predict`, `predict_proba` where available, and
`apply`.

- **Training.** Vulkan supports Exact mode, categorical features, constraints,
  ranking, multiple outputs, custom objectives, early stopping and continuation.
  Some work can run on the CPU, including split selection for features with
  many categories. Fast mode is CUDA-only. A separate Vulkan Fast mode
  did not deliver consistent performance gains across workloads.
- **GPU options.** Leave `device_quantize` unset for automatic selection.
  Set it to `True` to require GPU quantization of gradients and Hessians.
  Each selected GPU needs double-precision shader support (FP64) for this
  option and has its own `gpu_memory_budget`.
- **Repeated fits.** Use `with fb.vulkan_training_session():` for independent
  fits on one GPU. Use `init_model` to continue training an existing model.
- **Prediction.** Request scores, raw margins, leaf indices, exact or
  approximate SHAP contributions, or exact interactions with `predict`.
  File-to-file prediction writes scores or raw margins.
- **Rust.** The `vulkan` feature provides training and prediction without
  Python, including batch prediction from CSV, CSV.gz and Parquet.

See [Vulkan training and prediction](https://github.com/mdai001/FerrisBoost/blob/develop/documents/howto.md#vulkan-training-and-gpu-prediction)
for training limits, prediction options and examples.

### Multi-file training

Multi-file and partitioned datasets (list of files, directory, or glob pattern):

```python
model = fb.train(
    {"objective": "reg:squarederror", "max_depth": 8},
    ["train_part_0.parquet", "train_part_1.parquet"],  # or "data/partitions/" or "data/*.parquet"
    label="target",
    num_boost_round=200,
)
prediction = model.predict(["test_part_0.parquet", "test_part_1.parquet"])
```

For multi-file Parquet training, optionally bound and persist the quantized
feature-block cache:

```python
model = fb.train(
    {
        "objective": "reg:squarederror",
        "cache_budget_bytes": 0,       # force feature blocks to spill
        "cache_path": "./train-cache", # reuse across matching training calls
    },
    "data/partitions/",
    label="target",
    num_boost_round=200,
)
```

Validation reuses the training cuts without using the training cache path.
The feature-block budget does not cap total process RAM or GPU memory. Without
these options, multi-file Parquet uses the ordinary in-memory quantization
route. CSV and in-memory arrays do not support these cache options.

CSV files with no header use positional column indices:

```python
model = fb.train({"objective": "reg:squarederror"}, "train.csv", label=4, header=False)
prediction = model.predict("test.csv", header=False)
```

### Convenience APIs (NumPy, pandas & PyArrow)

For in-memory arrays or exploratory workflows where data is already loaded in Python:

```python
import numpy as np
import ferrisboost as fb

rng = np.random.default_rng(42)
X = rng.normal(size=(10_000, 20)).astype(np.float32)
y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.float32)

model = fb.train(
    {
        "objective": "binary:logistic",
        "max_depth": 6,
        "eta": 0.1,
        "nthread": 0,
    },
    X,
    label=y,
    num_boost_round=100,
)

probability = model.predict(X)
```

pandas DataFrames and PyArrow tables are also accepted:

```python
import pyarrow as pa

table = pa.table({"f0": X[:, 0], "f1": X[:, 1], "f2": X[:, 2]})
model = fb.train(
    {"objective": "binary:logistic", "max_depth": 6, "eta": 0.1},
    table,
    label=y,
    num_boost_round=100,
)
importance = model.get_score()
contributions = model.predict(table, pred_contribs=True)
```

For scikit-learn pipelines, install scikit-learn separately with
`python -m pip install scikit-learn`. Use `FerrisBoostClassifier`,
`FerrisBoostRegressor` or `FerrisBoostRanker` in your pipeline.

### XGBoost Interchange

FerrisBoost exchanges JSON models with XGBoost for supported objectives
and `gbtree` models with scalar leaves. For example, using the NumPy
arrays from the example above:

```python
import xgboost as xgb

model = fb.train({"objective": "binary:logistic"}, X, label=y)
model.save_model("model.json")
booster = xgb.Booster(model_file="model.json")
preds = booster.predict(xgb.DMatrix(X))
```

Use `fb.Model.load_model("xgb_model.json")` to load a compatible XGBoost
model. For file prediction or continuation from an imported model, save
it with feature names. Otherwise, pass arrays in the original feature order.

Choose a prediction device independently of the training backend.
Prediction defaults to CPU with automatic thread selection. In CUDA builds,
`use_gpu=True` lets FerrisBoost choose CPU or CUDA for ordinary scoring.
Pass an explicit `device` to choose a particular GPU. File prediction
validates the input schema and preserves row order.

File-to-file scoring with `Model.predict_to_parquet()` defaults to CPU. It uses bounded batches, preserves canonical input order, and writes `float32` predictions (one column for class indices, one per class for probabilities or multiclass margins, one per quantile for quantile models) without collecting the complete result in Python memory.

### Objectives and metrics

Supported objectives include `binary:logistic`, `reg:squarederror`, `count:poisson`, `reg:gamma`, `reg:tweedie`, `reg:pseudohubererror`, `reg:quantileerror`, `multi:softprob`, `multi:softmax`, `rank:ndcg`, `rank:pairwise`, and `rank:map`, plus `reg:logistic`, `binary:logitraw`, `binary:hinge`, `reg:squaredlogerror`, `reg:absoluteerror`, `reg:expectileerror`, `survival:cox`, and `survival:aft`. Survival objectives support CPU, CUDA exact and the experimental Vulkan exact backend. See the Python API How-To for objective details and compatibility. Supported `eval_metric` values include `rmse`, `mae`, `mape`, `mphe`, `rmsle`, `expectile`, `logloss`, `error`, `error@t`, `auc`, `aucpr`, `poisson-nloglik`, `gamma-nloglik`, `gamma-deviance`, `tweedie-nloglik@rho`, `quantile`, `cox-nloglik`, `aft-nloglik`, `interval-regression-accuracy`, `mlogloss`, `merror`, and ranking `ndcg`, `map`, and `pre` (with `@k`).

`fb.CustomMetric` adds batched Python evaluation metrics to `eval_metric`, including with custom objectives and scikit-learn estimators. Callbacks receive raw margins, labels, optional weights, and query offsets for ranking. These callbacks run on the CPU for all training backends.
See [Custom evaluation metrics](https://github.com/mdai001/FerrisBoost/blob/develop/documents/howto.md#custom-evaluation-metrics) for weighting and early stopping.

### Known limitations

* **CUDA:** training and prediction use one GPU per call. The `use_gpu=True` prediction option targets GPU 0.
* **Training bins and categories:** `max_bin` is at most 65535, and a categorical feature has at most 65,534 categories (codes `0..=65533`).
* **Vulkan training** supports Exact mode on a single host. Explicit GPU gradient quantization requires support on every selected GPU and a maximum depth setting from 0 through 14.
* **Explanations** support CPU, CUDA GPU 0 and Vulkan. CUDA leaf-index prediction requires GPU 0. File-to-file prediction writes scores or margins.

## Learn more

Project homepage: [mdai001.github.io/FerrisBoost](https://mdai001.github.io/FerrisBoost/).

Source code: [github.com/mdai001/FerrisBoost](https://github.com/mdai001/FerrisBoost).

See the [Python API How-To](https://github.com/mdai001/FerrisBoost/blob/develop/documents/howto.md) for installation details,
Parquet/CSV input formats, validation, early stopping, model persistence,
logging, [GPU training](https://github.com/mdai001/FerrisBoost/blob/develop/documents/howto.md#train-on-gpu),
[prediction](https://github.com/mdai001/FerrisBoost/blob/develop/documents/howto.md#prediction), and the
[parameter reference](https://github.com/mdai001/FerrisBoost/blob/develop/documents/howto.md#supported-parameters).

## Changelog

See the [Python API How-To](https://github.com/mdai001/FerrisBoost/blob/develop/documents/howto.md) for details.

### 0.2.1.post1

- Fixed a Vulkan Exact training bug that could produce incorrect models on wide datasets when gradients were quantized on the CPU.

### 0.2.1

- Substantially reduced Vulkan Exact training time on HIGGS compared with 0.2.0 in our [500-round benchmarks](#performance-vs-xgboost).
- Improved the stability of experimental Vulkan training under tight GPU memory budgets and reduced GPU memory use on wide datasets.
- Updated dependencies and raised the minimum NumPy version to 1.22. NumPy 2.x is supported. We tested NumPy 1.22.0 on Python 3.9 and NumPy 2.6.0 on Python 3.13.

### 0.2.0

- Added experimental [Vulkan training and prediction](#vulkan-training-and-prediction) on Linux and Windows, including support for compatible GPUs from different vendors on the same machine.
- Added `fb.list_gpus()` to discover CUDA and Vulkan devices. Use `device` to choose a prediction backend independently of training.
- Added Vulkan Exact training with optional GPU gradient quantization on one or more GPUs. CUDA Fast remains available for supported objectives.
- Added Vulkan leaf indices, SHAP contributions and interactions. Scikit-learn estimators now accept `gpu_memory_budget` and `device_quantize`.
- Added `fb.vulkan_training_session()` for repeated fits on one GPU and a Rust Vulkan API for training, prediction and explanations without Python.
- Improved automatic GPU memory management and training with large file inputs and disk-backed Parquet caches.

### 0.1.1.post1

- Updated Arrow/Parquet to 60.2.0, PyO3 to 0.30.1, Rust NumPy bindings to 0.30.0, and cudarc to 0.19.10. Python and Rust APIs remain unchanged.
- Bounded temporary decoder state for dense, wide Parquet inputs with fixed-width columns while preserving row and feature order.
- Source builds require Rust 1.88 or newer and maturin 1.16 or newer.

### 0.1.1

- Added loss-guided and symmetric growth on CPU and single-GPU CUDA exact and fast. Python and scikit-learn use `grow_policy`. Rust uses explicit training entry points that accept a `GrowPolicy`. [Tree growth parameters](https://github.com/mdai001/FerrisBoost/blob/develop/documents/howto.md#tree-growth-and-feature-interactions).
- Reduced CUDA split-search transfers for eligible resident blocks in loss-guided and symmetric growth.
- Reused training margins for matching evaluation inputs on CPU and CUDA exact. Reduced temporary allocations for independent evaluation sets and eliminated unused terminal prediction transfers in CUDA exact.
- Shared sorting for ungrouped binary AUC and AUCPR. Reduced NumPy allocation for multi-output Python evaluation metrics.
- Reused parsed Parquet metadata across parallel row-group reads and reduced extra reads and copies during spill training. Quiet file-to-Parquet prediction skips the row-count scan used for progress reporting.
- Removed temporary-file pre-sizing for single-worker model saves.
- Preserved the Rust `TrainParams` fields and module import paths. Loading a scikit-learn pickle from 0.1.0 defaults to depthwise growth on the next fit.

### 0.1.0

- Added cache budgets and persistent cache reuse for lists, directories, and globs of Parquet training files. A zero budget forces quantized feature blocks to disk. Validation shares the training cuts and uses its own temporary cache or in-memory blocks.
- Extended Python custom objectives to scalar regression, multiclass classification, and ranking on CPU and single-GPU CUDA exact and fast, with one batch callback per boosting round. Rust validates derivatives, applies row or query weights, and builds the trees. These objectives can be evaluated with built-in metrics or [`fb.CustomMetric`](https://github.com/mdai001/FerrisBoost/blob/develop/documents/howto.md#custom-evaluation-metrics), introduced in 0.0.9.
- Added prediction links for custom-objective models. The model stores built-in links or the name of a shape-preserving Python callback. Rebind named callbacks after loading or continuing the model. Raw-margin predictions and SHAP values are unchanged.
- Reduced temporary work in Parquet quantization and single-worker model I/O.

### 0.0.9

FerrisBoost 0.0.9 adds the API and features below.

- Added path-based `interaction_constraints` and per-tree `max_leaves`; trees remain depthwise, and lossguide is deferred.
- Added `feature_weights` for nested feature sampling and opt-in `sampling_method="gradient_based"`. Sampling supports CPU and CUDA exact, plus supported native objectives in CUDA fast mode.
- Added `reg:logistic`, `binary:logitraw`, `binary:hinge`, `reg:squaredlogerror`, `reg:absoluteerror`, and scalar `reg:expectileerror` on CPU and CUDA exact/fast.
- Added `survival:cox` and `survival:aft` on CPU and CUDA exact. Survival objectives explicitly reject CUDA fast; AFT supports exact, left-, right-, and interval-censored targets. Cox uses weighted grouped Breslow risk sets and tied-event handling that differ from XGBoost; see the [How-To](documents/howto.md#survival-objectives).
- Added Rust custom `Metric` and scalar `CustomObjective` extension points with Python batch adapters. Python custom objectives require `objective="reg:squarederror"` and support CPU/CUDA exact; CUDA fast, multiclass, ranking, and arbitrary custom prediction links are unsupported.
- Reduced overhead for repeated small-batch CPU predictions and improved GPU training on selected workloads.

### 0.0.8

- Added `max_bin` above 255 (up to 65535).
- Up to 65,534 categories per feature (was 254).
- Wide bins and many categories train on CPU and GPU.
- GPU speed optimizations.
- Fixed: rare split differences from XGBoost when two candidates have nearly equal gain.
- Named categories: pandas categories and Arrow / Parquet string dictionaries are stored in the model (XGBoost `cats` layout); named input is re-coded by value, and unseen categories raise `ValueError`.
- CSV text columns declared categorical train as named categories.
- Changed: models with integer categories now look up plain integer input by value, not as codes.
- Changed: Arrow integer dictionaries are read by value for models without category lists, as Parquet files are.
- Changed: pandas and Arrow integer columns are read by value like files (NumPy stays codes).
- Fixed: sklearn estimators handle Arrow dictionary columns like `train` (nulls are missing).
- Fixed: `cache_path` / `cache_budget_bytes` with unsupported input (such as several Parquet files) now raise instead of being ignored.
- Fixed: integer category values are mapped by value during continuation, without stale category state on estimator refit.
- Fixed: Arrow dictionary training, evaluation and prediction work without pandas installed.

### 0.0.7

- Added `base_margin`.
- Added training continuation (`init_model`; `xgb_model` also accepted).
- Added learning to rank (`rank:ndcg`, `rank:pairwise`, `rank:map`) and `FerrisBoostRanker`.
- Added unbiased learning to rank.
- Added ranking `auc` and `aucpr`.
- Added multiple quantiles in one model (`quantile_alpha` list).
- Added `strict_shape`.
- GPU prediction for categorical models and with `base_margin`.
- SHAP values on GPU.
- Continue training from XGBoost models with file input.
- Multiclass and multi-quantile `predict_to_parquet` now stream.
- Faster file prediction for wide data.
- Changed: input validation errors that surfaced as `RuntimeError` are now `ValueError`.
- Faster CPU training.
- GPU speed optimizations.

### 0.0.6

- Added categorical features (`feature_types`, pandas `category` columns, Arrow dictionaries).
- Added feature importance and SHAP values (`Model.get_score`, `pred_contribs`, `pred_interactions`, `pred_leaf`).
- Added scikit-learn estimators `FerrisBoostClassifier` and `FerrisBoostRegressor`.
- Added `reg:quantileerror`.
- Added the `missing` parameter.
- Added `colsample_bylevel` and `colsample_bynode`.
- Added `iteration_range` to `predict`.
- Added `Model.objective` and `Model.num_class`.
- Faster CPU training.
- GPU speed optimizations.

### 0.0.5

- Changed: `base_score` is now estimated from the training labels when not set, as in XGBoost, so default models differ from 0.0.4.
- Changed: feature values equal to the largest `float32` value are now rejected.
- Added `alpha`, `max_delta_step` and `scale_pos_weight`.
- Added Poisson, Gamma, Tweedie and Pseudo-Huber objectives.
- Added multiclass (`multi:softprob`, `multi:softmax`).
- Added new evaluation metrics, including `aucpr`.
- GPU fast mode supports all new objectives.
- Faster CPU training.
- Bug fixes.

### 0.0.4

- Added sample weights (`weight=`).
- Added `eval_metric`.
- Added `monotone_constraints`.
- Fixed: validation files and tables are now matched to the training features by column name, not by position.
- Fixed: exceptions raised in callbacks are no longer lost.
- Fixed: loading a multi-target XGBoost model now raises an error.
- Clearer errors for infinite feature values, empty validation sets and other invalid inputs.

### 0.0.3

- Improved data-loading and model I/O performance.
- Reduced prediction overhead and improved throughput.
- Improved GPU training performance.

Performance gains vary by workload and execution mode.

## License

Apache-2.0.
