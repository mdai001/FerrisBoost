# FerrisBoost Python API How-To

Train directly from Parquet, CSV or CSV.gz without building a `DMatrix`
or `QuantileDMatrix`. You can also pass NumPy arrays, pandas DataFrames
or PyArrow tables. FerrisBoost uses familiar XGBoost parameter names and
can [exchange compatible `gbtree` JSON models](#save-load-and-exchange-models-with-xgboost)
with XGBoost.

[Column-first streaming GPU training](#train-on-gpu) lets CUDA and
experimental Vulkan train on data larger than GPU memory. Each selected
GPU needs enough memory for the row buffers and at least one working
block of columns.

This guide targets FerrisBoost **0.2.1.post1**. [Vulkan training and GPU prediction](#vulkan-training-and-gpu-prediction)
are experimental. Vulkan training uses Exact mode. For Fast mode, see
[CUDA training](#cuda-training). You can also [select a prediction device](#selecting-a-prediction-device)
independently of the training device.

## Choose the input form

For large datasets, pass a file path to avoid loading the entire table
into Python. Parquet is the preferred format. For data already in memory,
pass a NumPy array, a pandas DataFrame or a PyArrow table. NumPy is
required. Install pandas or PyArrow only if you use those input forms.

```python
import ferrisboost as fb

params = {"objective": "binary:logistic"}
model = fb.train(params, "train.parquet", label="target")
```

See [NumPy training](#train-from-numpy-arrays) for array input and
[GPU training](#train-on-gpu) for device selection.

## Install

FerrisBoost 0.2.1.post1 requires Python 3.9 or later and NumPy 1.22 or later,
including NumPy 2.x. We tested Python 3.9 with NumPy 1.22.0 and Python
3.13 with NumPy 2.6.0.

Install the latest stable release from [PyPI](https://pypi.org/project/ferrisboost/)
in a new environment.
With `uv` on Linux, use the following commands.

```bash
uv venv .venv
source .venv/bin/activate
uv pip install ferrisboost
```

On Windows with PowerShell, select the virtual environment directly.

```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe ferrisboost
```

On compatible x86-64-v3 systems, you can use
`uv pip install ferrisboost-v3` instead. Install only one distribution
in each environment. You can also [build from source](#install-from-the-source-tree).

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

Examples of GPU families to check include AMD Radeon, Intel Arc and
integrated Intel graphics, and NVIDIA GeForce. The 0.2.0 validation
included AMD and NVIDIA GPUs on Windows, including a mixed pair. Intel
hardware has not been verified in this release. A vendor name or an entry
in [`fb.list_gpus()`](#list-available-gpus) alone does not guarantee that a
particular workload will fit or that every optional feature is available.

For one CUDA GPU use `device="cuda"`. For Vulkan use `device="vulkan"`
or select a listed adapter explicitly. Pass the selector to both training
and prediction when using the native Python model API.

#### Install and check GPU drivers

**Windows.** For CUDA, install the [NVIDIA graphics driver](https://www.nvidia.com/en-us/drivers/).
For Vulkan, install a current graphics driver for each GPU from
[AMD](https://www.amd.com/en/support/download/drivers.html),
[Intel](https://www.intel.com/content/www/us/en/download-center/home.html)
or [NVIDIA](https://www.nvidia.com/en-us/drivers/). On a laptop, check the
manufacturer's driver recommendations.

**Linux.**[^wsl] For NVIDIA GPUs, follow the [NVIDIA driver installation guide](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/index.html)
or the [Ubuntu instructions](https://documentation.ubuntu.com/server/how-to/graphics/install-nvidia-drivers/).
For Vulkan, install the [Vulkan loader](https://docs.vulkan.org/guide/latest/loader.html)
and a driver for your GPU. On Debian and Ubuntu, the loader package is
[`libvulkan1`](https://packages.debian.org/stable/libvulkan1). The optional
[`vulkan-tools`](https://packages.debian.org/stable/vulkan-tools) package
provides `vulkaninfo`.

```bash
sudo apt update
sudo apt install libvulkan1 vulkan-tools
```

For AMD and Intel GPUs supported by Mesa, also install
[`mesa-vulkan-drivers`](https://packages.ubuntu.com/noble/amd64/mesa-vulkan-drivers).
For NVIDIA, use the Vulkan driver supplied with the NVIDIA graphics driver.

```bash
# For compatible AMD or Intel GPUs using Mesa
sudo apt install mesa-vulkan-drivers
```

**Verify the installation.** Run `nvidia-smi` for the NVIDIA driver or
`vulkaninfo --summary` for Vulkan if the tool is installed. Then check
which selectors FerrisBoost sees in your Python environment.

```bash
python -c "import ferrisboost as fb; print(fb.list_gpus())"
```

Use a selector listed for the desired backend. A missing CUDA selector
does not prevent Vulkan use. If no GPU is listed, see
[device troubleshooting](#a-prediction-device-or-vulkan-adapter-is-unavailable).

**Optional developer tools.** If you also need to build CUDA kernels,
see NVIDIA's CUDA Toolkit instructions for
[Linux](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/) or
[Windows](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/).
Skip this step for the FerrisBoost wheels.

### Install from the source tree

FerrisBoost requires Python 3.9 or newer and Rust 1.88 or newer. For development,
create a UV-managed virtual environment and install Maturin into it:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install "maturin>=1.16,<2"

# Choose one build. Both include CPU and Vulkan support.
uv run --no-sync maturin develop --release

# CUDA build with bundled PTX
uv run --no-sync maturin develop --release --features "cuda,python,pyo3/extension-module"
```

CPU use requires no GPU drivers. Vulkan needs a system loader and a
compatible driver. The Python `vulkan` extra remains available for
compatibility and installs no additional packages.

Use a release build for training or benchmarking. A debug build is
substantially slower.

To build a local Python wheel, run `uv run --no-sync maturin build --release`.
For a CUDA build, add `--features "cuda,python,pyo3/extension-module"`.

The portable distribution is `ferrisboost`. Install `ferrisboost-v3` in a
separate environment for CPUs with x86-64-v3 support. Both distributions
provide the `ferrisboost` import and model format. Wheels support Python 3.9 or
later on x86-64 Linux (glibc 2.34 or later) and Windows.

Check the installed package:

```python
import ferrisboost as fb

print(fb.__version__)
```

## Train from NumPy arrays

Pass a two-dimensional feature matrix and a one-dimensional label array:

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
        "max_bin": 255,
        "nthread": 0,
    },
    X,
    label=y,
    num_boost_round=100,
)

probability = model.predict(X)
margin = model.predict(X, output_margin=True)
```

Training converts array-like input to a C-contiguous `float32` matrix when
necessary. Labels are flattened and converted to contiguous `float32`.
Missing feature values may be represented by `NaN` (or by a sentinel you
declare with `missing`, see [Missing values](#missing-values-and-the-missing-sentinel));
labels must not contain `NaN`.

`nthread=0` uses the physical core count up to the parallelism available
to the process. If the core count is unknown, it uses the available
parallelism. Set a positive integer to request an exact thread count.

## Regression

Use `reg:squarederror` for regression:

```python
target = (2.0 * X[:, 0] - 0.25 * X[:, 1]).astype(np.float32)

model = fb.train(
    {
        "objective": "reg:squarederror",
        "max_depth": 5,
        "eta": 0.05,
        "nthread": 0,
    },
    X,
    label=target,
    num_boost_round=200,
)

prediction = model.predict(X)
```

For squared-error models, normal predictions and raw-margin predictions are
the same.

### Additional scalar objectives

These objectives support CPU, CUDA Exact, CUDA Fast and experimental Vulkan Exact.

| Objective | Use it for | Labels | Prediction | Default metric |
|---|---|---|---|---|
| `binary:logitraw` | Binary classification when raw margins are useful | Values in `[0, 1]` | Raw margin | `logloss` (applies sigmoid); `rmse` uses the raw margin |
| `binary:hinge` | Binary classification decisions without probabilities | Values in `[0, 1]` | Class decision `0` or `1` (`margin > 0` is positive) | `error` |
| `reg:squaredlogerror` | Regression with squared log error | Finite and `> -1` | Raw margin | `rmsle` |
| `reg:absoluteerror` | Regression with absolute error | Any finite value | Identity | `mae` |
| `reg:expectileerror` | Asymmetric squared regression | Any finite value | Identity | `expectile` |

`binary:logitraw` uses logistic gradients but returns the raw margin from
`predict`; `predict_proba` in the sklearn classifier applies sigmoid. Its
`logloss` metric also applies sigmoid, while `rmse` measures the raw margin.
For `binary:hinge`, sklearn `predict_proba` raises `ValueError` because the
objective produces class decisions, not probabilities.

`reg:squaredlogerror` requires labels greater than `-1`; its predictions stay
in margin space. The objective's gradient guards its logarithm near `-1`, but
the `rmsle` metric requires predictions greater than `-1` to compute `log1p`.

`reg:absoluteerror` uses an adaptive, round-level smooth majorization of MAE
with a weighted residual scale, then passes gradient/Hessian pairs to the
regular tree fitter. It does not choose leaves by taking a weighted median.
When `base_score` is unset, its starting score is one Newton correction from
the weighted label mean.

`reg:expectileerror` requires the scalar parameter `expectile_alpha` in
`[0, 1]`; arrays are not supported. For residual `prediction - label`, the
positive-residual side is weighted by `1 - expectile_alpha` and the
negative-residual side by `expectile_alpha`. Its default `expectile` metric
uses the same alpha. Its estimated starting score is one Newton correction
from the weighted label mean.

### Probability regression

Use `objective="reg:logistic"` for continuous targets in `[0, 1]`. Predictions
are probabilities; `output_margin=True` returns raw margins. It shares the
same device options as `binary:logistic`. It retains its own objective name
when saved and uses probability-space `rmse`
as its default evaluation metric. Explicit `base_score` values also lie in
`[0, 1]`. Use `FerrisBoostRegressor(objective="reg:logistic")` with sklearn.

## Count, positive, and robust regression objectives

Besides `reg:squarederror`, these regression objectives follow XGBoost's
definitions:

| Objective | Use it for | Labels | Link | Default metric |
|---|---|---|---|---|
| `count:poisson` | Non-negative counts | `>= 0` | `exp` | `poisson-nloglik` |
| `reg:gamma` | Strictly positive, skewed targets | `> 0` | `exp` | `gamma-deviance` |
| `reg:tweedie` | Non-negative targets with many zeros and a positive tail (insurance claims, for example) | `>= 0` | `exp` | `tweedie-nloglik@rho` |
| `reg:pseudohubererror` | Targets with outliers | any | identity | `mphe` |

The three log-link objectives (`count:poisson`, `reg:gamma`, `reg:tweedie`)
predict `exp(margin)`, so predictions are positive; `output_margin=True`
returns the margin before `exp`. Labels that violate the requirement in the
table are rejected before training starts.

Two parameters belong to specific objectives:

- `tweedie_variance_power` (default `1.5`, must be in `[1, 2)`) selects the
  Tweedie distribution. Values near `1` behave like Poisson and values near
  `2` like gamma. The default metric is named after it, for example
  `tweedie-nloglik@1.5`.
- `huber_slope` (default `1`, must be non-zero) is the pseudo-Huber slope. The
  `mphe` metric uses the same value.

```python
rng = np.random.default_rng(7)
Xr = rng.normal(size=(5_000, 8)).astype(np.float32)
rate = np.exp(0.5 * Xr[:, 0] - 0.3 * Xr[:, 1])

counts = rng.poisson(rate).astype(np.float32)
model = fb.train(
    {"objective": "count:poisson", "max_depth": 4, "eta": 0.1},
    Xr, label=counts, num_boost_round=100,
)
expected_counts = model.predict(Xr)          # exp(margin), always positive

durations = rng.gamma(2.0, rate / 2.0).astype(np.float32) + 1e-3
model = fb.train(
    {"objective": "reg:gamma", "max_depth": 4, "eta": 0.1},
    Xr, label=durations, num_boost_round=100,
)

noisy = (3.0 * Xr[:, 0] + rng.standard_t(2, size=5_000)).astype(np.float32)
model = fb.train(
    {"objective": "reg:pseudohubererror", "huber_slope": 2.0, "max_depth": 4},
    Xr, label=noisy, num_boost_round=100,
)

claims = np.where(rng.random(5_000) < 0.4, 0.0, rng.gamma(2.0, rate)).astype(np.float32)
model = fb.train(
    {"objective": "reg:tweedie", "tweedie_variance_power": 1.3, "max_depth": 4},
    Xr, label=claims, num_boost_round=100,
)
```

For `count:poisson`, an unset `max_delta_step` becomes `0.7`, as in XGBoost's
learner. It is applied to the Poisson Hessian and to the tree's leaf-weight
clamp (see [Regularization and class imbalance](#regularization-and-class-imbalance)).
Passing `max_delta_step` explicitly, including `0`, overrides that default.

The log-link objectives need a positive `base_score`, because the starting
margin is `log(base_score)`. The estimated default is positive whenever the
labels are not all zero. If every label is `0` (possible for Poisson and
Tweedie), pass an explicit positive `base_score`. See
[Starting prediction](#starting-prediction-base_score).

All of these objectives work with sample weights, monotone constraints,
`alpha`, `max_delta_step`, GPU training and XGBoost model exchange.

### Quantile regression

`reg:quantileerror` fits conditional quantiles and requires `quantile_alpha`
in `[0, 1]` (XGBoost has no default either): one value, or an ascending list
for several quantiles in one model (see [Several quantiles in one
model](#several-quantiles-in-one-model)):

```python
upper = fb.train(
    {"objective": "reg:quantileerror", "quantile_alpha": 0.9, "max_depth": 4},
    Xr, label=noisy, num_boost_round=100,
    evals=[(Xr, noisy, "train")],              # default metric: quantile
)
q90 = upper.predict(Xr)                        # identity link
```

This is the XGBoost 3.4.1 objective, which is a smoothed pinball loss rather
than the textbook subgradient. Every round it computes one global scale from
all rows' current predictions, so its gradients are not a function of a single
row. The starting prediction (`base_score`, when unset) is the `quantile_alpha`
quantile of the labels (linear interpolation without weights, a step function
with weights). The `quantile` metric is the pinball loss at the same alpha, and
it is the default metric for this objective. CPU and exact GPU training use
the same serial sum for the global scale, independent of `nthread`. XGBoost
can sum in a different order. Matching bin boundaries alone does not guarantee
identical trees.

CUDA fast mode is repeatable, but results can differ from the CPU.
CUDA exact mode matches the CPU.

#### Several quantiles in one model

Pass an ascending list to train one model with one output per quantile, as
XGBoost does with `quantile_alpha=[0.1, 0.5, 0.9]`:

```python
model = fb.train(
    {"objective": "reg:quantileerror", "quantile_alpha": [0.1, 0.5, 0.9], "max_depth": 4},
    Xr, label=noisy, num_boost_round=100,
    evals=[(Xr, noisy, "train")],              # one averaged "quantile" metric
)
q = model.predict(Xr)                          # shape (n, 3), one column per alpha
```

Each round builds one tree per quantile (`num_class`-style, XGBoost's
`one_output_per_tree`), so `model.num_trees` is `3 * num_boost_round`. Every
quantile has its own global scale and its own starting prediction: the
`quantile_alpha_j` quantile of the labels (an explicit `base_score` is used for
every quantile). `predict` sorts each row ascending so quantiles never cross,
exactly as XGBoost does; `output_margin=True` returns the unsorted per-quantile
scores. The `quantile` metric averages the pinball loss over all rows and
quantiles (and the early-stopping rule uses it); other metrics are rejected for
several quantiles because the prediction and the label have different shapes.
`quantile_alpha` values must be in `[0, 1]` and ascending (repeats are allowed),
and at most 64 are accepted. SHAP values, `pred_leaf`, `iteration_range`
(rounds, `num_boost_round`-style) and `get_score` work as for multiclass models:
`pred_contribs` returns `(n, n_quantiles, n_features + 1)`. The model JSON
stores `num_target` and a vector `base_score`, and XGBoost loads it and
FerrisBoost can load compatible XGBoost models. `predict_to_parquet`
writes one column per quantile, `prediction_0`, `prediction_1`, ...

## Regularization and class imbalance

Three parameters have the semantics of their XGBoost namesakes:

- `alpha` (alias `reg_alpha`, default `0`): L1 regularization on leaf weights.
  The leaf weight is soft-thresholded, so small gradients no longer produce a
  leaf value, and the split gain accounts for the L1 term.
- `max_delta_step` (default `0`, meaning no limit): the largest absolute leaf
  weight, before it is scaled by `eta`. A small positive value (1 to 10) can
  stabilize logistic regression on very unbalanced data. For `count:poisson`
  the unset default is `0.7` (see above).
- `scale_pos_weight` (default `1`): multiplies the gradient and Hessian of rows
  whose label is `1`. A common choice for unbalanced binary data is
  `sum(negative) / sum(positive)`.

```python
neg, pos = (y == 0).sum(), (y == 1).sum()

model = fb.train(
    {
        "objective": "binary:logistic",
        "alpha": 0.5,
        "max_delta_step": 1.0,
        "scale_pos_weight": neg / pos,
    },
    X,
    label=y,
    num_boost_round=200,
)
```

Notes:

- `scale_pos_weight` multiplies the gradient and Hessian weights of rows
  whose label is exactly `1`. It applies to `binary:logistic`, `reg:logistic`,
  `binary:logitraw`, `reg:squaredlogerror`, `reg:squarederror`, and `reg:gamma`.
  Evaluation metrics and the quantile sketch still use the sample weights alone.
  Custom objectives require `scale_pos_weight=1`.
- For these six objectives, when `base_score` is unset and the `float32`
  value of `scale_pos_weight` differs from `1` by more than `1e-6`, the
  initial score comes from one Newton step. Class weighting can change
  probability calibration.
- All three parameters work on CPU and GPU. With `gpu_math="exact"`, GPU models
  stay byte-identical to CPU models.

## Survival objectives

Both survival objectives use native Rust losses and derivatives. They support
CPU, CUDA exact and Vulkan exact training. CUDA fast raises an error.
Predictions use `exp(raw_margin)`.

`survival:cox` accepts signed times: positive labels indicate events, while
nonpositive labels indicate censoring at the absolute time. The initial risk
score is `1`. Tied events use grouped Breslow risk sets. Sample weights enter
both the risk sets and event counts; zero-weight rows have no effect on the
loss. This weighted, tied-event training convention differs from XGBoost's
convention, so model interchange does not imply identical training results.
The default metric is `cox-nloglik`, normalized by total event weight.

`survival:aft` accepts separate lower and upper time bounds. Lower bounds
must be finite and nonnegative; upper bounds must be positive and may be
`+inf`. Equal bounds specify an exact positive event time; `(0, upper)` is
left-censored, `(lower, +inf)` is right-censored, and finite unequal bounds
specify interval censoring. `(0, +inf)` is uninformative.

```python
model = fb.train(
    {"objective": "survival:aft", "aft_loss_distribution": "normal",
     "aft_loss_distribution_scale": 1.0},
    X, label=(lower, upper),
    evals=[(X_valid, (lower_valid, upper_valid), "valid")],
)
```

The explicit form is `label_lower_bound=lower, label_upper_bound=upper`.
For files, use column names (or indices with `header=False`); both columns
are excluded from features. `label="lower", label_upper_bound="upper"` is
also accepted for file input. File evaluation sets use the same column
selectors. The sklearn regressor accepts targets with shape `(n_samples, 2)`; its
`score` returns negative AFT log likelihood, including optional sample weights.
For Cox models, `score` returns negative Cox log likelihood. Both use the
parameters stored in the fitted model and are maximized during model selection.

`aft_loss_distribution` accepts `normal`, `logistic` or `extreme`; the scale
must be finite and positive. The initial predicted time is `0.5`. The default
metric is `aft-nloglik`; `interval-regression-accuracy` is also supported and
is maximized by early stopping. Point-label and ordinary custom metrics are
rejected for AFT to avoid silently discarding censoring bounds. AFT gradients
are clipped to `[-15, 15]`, Hessians to `[1e-16, 15]`, and reported likelihoods
use a `1e-12` floor. Exact-event likelihoods are densities and may exceed
`1`, so their negative log likelihood may be negative. Continuation keeps
the AFT distribution and scale, or the expectile alpha, fixed; changing
these objective parameters raises an error.

## Starting prediction (`base_score`)

When you train a new model without setting `base_score`, the objective
determines its starting prediction.

| Objective | Default `base_score` |
|---|---|
| `reg:squarederror`, `binary:logistic`, `reg:logistic`, `binary:logitraw`, `reg:squaredlogerror`, `count:poisson`, `reg:gamma`, `reg:tweedie` | The label mean (weighted if weights are given) |
| `reg:pseudohubererror`, `binary:hinge` | One Newton step from margin `0` |
| `reg:absoluteerror`, `reg:expectileerror` | One Newton correction from the weighted label mean |
| The six objectives that use [`scale_pos_weight`](#regularization-and-class-imbalance), when its `float32` value differs from `1` by more than `1e-6` | One Newton step from margin `0` |
| `reg:quantileerror` | The label quantile for each requested alpha, interpolated without weights and taken from the weighted cumulative distribution with weights |
| `survival:cox`, `survival:aft` | Initial risk `1` for Cox and initial time `0.5` for AFT |
| Custom objectives | Raw margin `0` for each output |
| `multi:softprob`, `multi:softmax` | Per-class log-frequency margins, centered to mean zero |
| `rank:ndcg`, `rank:pairwise`, `rank:map` | One Newton step from score `0` on the objective's gradients (close to `0`) |

To use the fixed starting prediction from FerrisBoost 0.0.4 for
`binary:logistic` or `reg:squarederror`, set `"base_score": 0.5` explicitly.
Matching the starting prediction alone does not reproduce a fitted model.

`base_score` is in the space after the objective's transform: a probability for
`binary:logistic` and `reg:logistic` (any value in `[0, 1]`, so that all-0 or all-1 labels train),
a raw margin for `binary:logitraw` and `binary:hinge`, a mean for the log-link
objectives (it must be positive), and a margin for multiclass objectives.
A single explicit value applies to all classes or quantiles. Cox and AFT use
positive risk and time values, respectively. The model stores the starting
prediction for use at prediction time.

## Validation and early stopping

For in-memory data, each validation entry is a
`(features, labels, name)` tuple, or `(features, labels, weights, name)` for a
weighted validation set (see [Sample weights](#sample-weights)).

To monitor training data, include it in `evals`. Use a separate validation
set for early stopping when evaluating generalization.

```python
X_train, X_valid = X[:8_000], X[8_000:]
y_train, y_valid = y[:8_000], y[8_000:]
history = {}

model = fb.train(
    {
        "objective": "binary:logistic",
        "max_depth": 6,
        "eta": 0.1,
    },
    X_train,
    label=y_train,
    num_boost_round=500,
    evals=[(X_valid, y_valid, "valid")],
    early_stopping_rounds=20,
    evals_result=history,
    verbose_eval=10,
)

print(model.best_iteration)
print(model.best_score)
print(history["valid"]["logloss"])
```

FerrisBoost automatically reuses the training cuts for validation data. This
is required for consistent bin assignments.

When both the training data and a validation table are pyarrow tables, the
validation columns are matched to the training features by name, so their order
may differ. A validation table with missing or extra columns is rejected. NumPy
arrays have no column names and are matched by position.

Feature values must be finite or missing (`NaN`). The exact largest `float32`
value (`numpy.finfo(numpy.float32).max`) is reserved for split boundaries and is
rejected in training, validation and prediction features alike, so the two can
never route it differently; rescale such a feature first.
Finite values that overflow while computing gradients or Hessians produce a
training error instead of being silently converted to fixed-point integers.
Values of `±inf` are rejected
during training, as in XGBoost.

Early stopping watches the last configured metric of the last validation set,
as in XGBoost. Use `early_stopping_rounds=None` to disable it. With a metric to
watch, `0` stops after the first round. In `fb.train`, this setting has no effect
without a validation metric. The scikit-learn estimators require `eval_set` when early
stopping is configured.

Choose metrics with `params["eval_metric"]`, either one name or a list:

```python
model = fb.train(
    {"objective": "binary:logistic", "eval_metric": ["logloss", "auc"]},
    X_train,
    label=y_train,
    num_boost_round=500,
    evals=[(X_valid, y_valid, "valid")],
    early_stopping_rounds=20,  # watches auc, the last metric
)
```

| Metric | Objectives | Definition |
|---|---|---|
| `rmse` | single-output objectives except AFT and ranking | Root mean squared error on the transformed prediction (probabilities for `binary:logistic` and `reg:logistic`, `exp(margin)` for log-link objectives); `binary:logitraw` uses its raw margin, as in XGBoost |
| `mae` | single-output objectives except AFT and ranking | Mean absolute error on the transformed prediction; the default for `reg:absoluteerror` |
| `rmsle` | single-output objectives except AFT and ranking | Root mean squared error between `log1p` predictions and labels; predictions must be greater than `-1` |
| `expectile` | `reg:expectileerror` | Expectile loss using `expectile_alpha` |
| `mape` | single-output objectives except AFT and ranking | Mean absolute percentage error, `abs((label - prediction) / label)` |
| `mphe` | single-output objectives except AFT and ranking | Mean pseudo-Huber error; uses `huber_slope` for `reg:pseudohubererror` and `1` otherwise |
| `logloss` | `binary:logistic`, `reg:logistic`, `binary:logitraw` | Negative log-likelihood; `binary:logitraw` margins are passed through sigmoid |
| `error` | `binary:logistic`, `reg:logistic`, `binary:logitraw`, `binary:hinge` | Error rate at threshold 0.5 for probability outputs; hinge uses its class decisions |
| `error@t` | `binary:logistic`, `reg:logistic`, `binary:logitraw`, `binary:hinge` | Error rate at threshold `t`, for example `error@0.7` |
| `auc` | `binary:logistic`, `reg:logistic`, `binary:logitraw`, ranking objectives | Area under the ROC curve; tied predictions share a trapezoid. Larger is better, so early stopping maximizes it. With query groups: mean over the groups, see [Learning to rank](#learning-to-rank) |
| `aucpr` | `binary:logistic`, `reg:logistic`, `binary:logitraw`, ranking objectives | Area under the precision-recall curve. Larger is better, so early stopping maximizes it. With query groups: mean over the groups |
| `poisson-nloglik` | single-output objectives except AFT and ranking | Negative Poisson log-likelihood |
| `gamma-nloglik` | single-output objectives except AFT and ranking | Negative gamma log-likelihood |
| `gamma-deviance` | single-output objectives except AFT and ranking | Gamma residual deviance |
| `tweedie-nloglik@rho` | single-output objectives except AFT and ranking | Negative Tweedie log-likelihood at variance power `rho` in `[1, 2)`, for example `tweedie-nloglik@1.5`. The `@rho` part is required |
| `quantile` | `reg:quantileerror` | Pinball loss at `quantile_alpha` (the mean over all quantiles of a multi-quantile model); the objective's default metric |
| `cox-nloglik` | `survival:cox` | Weighted grouped Breslow negative log likelihood per event weight |
| `aft-nloglik` | `survival:aft` | Mean negative interval/event log likelihood |
| `interval-regression-accuracy` | `survival:aft` | Fraction of predictions inside the target intervals; higher is better |
| `mlogloss` | `multi:softprob`, `multi:softmax` | Multiclass negative log-likelihood |
| `merror` | `multi:softprob`, `multi:softmax` | Multiclass error rate |
| `ndcg`, `ndcg@k`, `ndcg@k-` | ranking objectives | Mean NDCG over the query groups (group weights if given); `@k` truncates, `-` scores a group without relevant documents as 0; see [Learning to rank](#learning-to-rank) |
| `map`, `map@k`, `map@k-` | ranking objectives | Mean average precision (binary labels) |
| `pre@k` | ranking objectives | Precision at `k` (binary labels) |

Choose a metric that fits the range of the labels and predictions.
For example, use positive predictions for Poisson, Gamma and Tweedie
likelihoods. Gamma also requires positive labels. Multiclass objectives
accept only `mlogloss` and `merror`. Multi-quantile models accept only
`quantile`.

`evals_result` uses normalized metric names. For example, `error@0.5` is
stored as `error`, and `tweedie-nloglik@1.50` becomes
`history["valid"]["tweedie-nloglik@1.5"]` for a validation set named `valid`.

Without `eval_metric`, the objective selects the default: `logloss` for
`binary:logistic` and `binary:logitraw`, `error` for `binary:hinge`, `rmse` for `reg:logistic` and `reg:squarederror`, `rmsle` for `reg:squaredlogerror`, `mae` for `reg:absoluteerror`, `expectile` for `reg:expectileerror`, `poisson-nloglik` for
`count:poisson`, `gamma-deviance` for `reg:gamma`, `tweedie-nloglik@rho` (with
the objective's `tweedie_variance_power`) for `reg:tweedie`, `mphe` for
`reg:pseudohubererror`, `quantile` for `reg:quantileerror`, `cox-nloglik` for
`survival:cox`, `aft-nloglik` for `survival:aft` and `mlogloss` for both
multiclass objectives. With the default top-32 pair selection, ranking uses
`ndcg@32` for `rank:ndcg` and `rank:pairwise` and `map@32` for `rank:map`.
See [Learning to rank](#learning-to-rank) for other pair settings.
Built-in metrics apply their documented weighting rules to weighted validation data.

Like `xgboost.Booster.predict`, `Model.predict()` uses all trees by default,
including trees built after the best iteration. To predict with the early-
stopping optimum:

```python
best_prediction = model.predict(
    X_valid,
    iteration_range=(0, model.best_iteration + 1),
)
```

## Custom evaluation metrics

Wrap a batch function in `fb.CustomMetric` and pass it
through `eval_metric`, alone or in a list with built-in metric names. It works
with built-in and [custom objectives](#custom-objectives) on CPU, CUDA and
Vulkan. The callback runs on the host. AFT requires a built-in metric that
uses both bounds.

```python
def raw_rmse(predictions, labels, sample_weight, group_ptr):
    squared_error = (predictions - labels) ** 2
    return float(np.sqrt(np.average(squared_error, weights=sample_weight)))

metric = fb.CustomMetric("raw_rmse", raw_rmse)
model = fb.train(
    {"objective": "reg:squarederror", "eval_metric": ["rmse", metric]},
    X_train, label=y_train, num_boost_round=200,
    evals=[(X_valid, y_valid, "valid")], early_stopping_rounds=10,
)
```

The function receives **raw margins**, including any base margin. Predictions
have shape `(rows,)` for one output and `(rows, outputs)` for multiclass or
multi-quantile models. Labels and predictions are `float32` arrays. Weights are
`None` or the validation weights: per row for ordinary objectives, per query
group for ranking. Query groups are `None` or a `uint32` array of row offsets.
The function applies any weighting it needs and returns one finite scalar;
FerrisBoost does not weight that scalar again.

Set `greater_is_better=True` for a metric to maximize. The last metric of the
last validation set still controls early stopping. Rust owns evaluation
ordering, result validation, history and stopping; Python is called once per
metric and validation set each round. Built-in metrics stay native. Callback
exceptions propagate with their original Python type and stop the round before
it is recorded.

Input arrays are owned snapshots that the callback can retain safely. Creating
them has a copy cost; Python metric callbacks run on the host and are not
compiled into CUDA. The descriptor also works with sklearn estimators.
`FerrisBoostRanker.score` negates a lower-is-better custom metric so that a
larger sklearn score is always better. Callback code is not stored in model
files; supply the metric again when continuing training.

Rust users implement the public `ferrisboost::metrics::Metric` trait and pass
`Box<dyn Metric>` values through `TrainConfig.eval_metrics`. The fallible
`try_eval_grouped` hook can return evaluation errors to training; implement
weight/group support explicitly when the metric needs it.

## Custom objectives

Pass an `fb.CustomObjective` descriptor through `custom_objective`. The
descriptor kind must match the training objective:

| Kind | Training objective | Callback arguments |
|---|---|---|
| `scalar` (default) | `reg:squarederror` | `(raw_margin, labels)` |
| `multiclass` | `multi:softprob` or `multi:softmax` | `(raw_margin, labels)` |
| `ranking` | `rank:ndcg`, `rank:pairwise`, or `rank:map` | `(raw_margin, labels, group_ptr)` |

All three kinds work on CPU, Vulkan Exact and a single CUDA device in Exact
or Fast mode. The Python callback computes gradients and Hessians on the
host even when you use [Vulkan device quantization](#training-and-sampling).
Custom objectives require `scale_pos_weight=1`.

```python
def squared_error(raw_margin, labels):
    grad = np.ascontiguousarray(raw_margin - labels, dtype=np.float32)
    hess = np.ones(labels.shape, dtype=np.float32)
    return grad, hess

custom_obj = fb.CustomObjective("squared_error", squared_error)
model = fb.train(
    {"objective": "reg:squarederror", "custom_objective": custom_obj},
    X_train, label=y_train, num_boost_round=200,
    evals=[(X_valid, y_valid, "valid")],
)
```

The callback receives `(raw_margin, labels)` as owned one-dimensional
`float32` NumPy snapshots and returns exactly `(gradient, hessian)`: two
one-dimensional, C-contiguous `float32` arrays with one value per row. Return
unweighted values; FerrisBoost validates finite gradients and non-negative
finite Hessians, applies sample weights once, then samples rows for the tree.
The custom objective uses the shared Newton leaf rules. Its default starting
margin is `0` (set `base_score` to override it), predictions use the identity
link, and its default metric is RMSE.

The native extension point is the Rust
`ferrisboost::custom_objective::CustomObjective` trait. Its scalar `gradients`
method fills a `GradPair` slice. Grouped methods provide the equivalent
contract for multiclass and ranking.

Model JSON stores the custom objective name, not callback code. The objective callback is needed for training. It is not used during prediction. Continuing training with `init_model`
requires passing a custom objective descriptor with the same name again; the
name does not verify that its callback code is equivalent, which is the user's
responsibility.

### Multiclass and ranking callbacks

For multiclass, the callback is called once per boosting round with owned,
C-contiguous `float32` arrays: raw margins shaped `(n_rows, n_classes)` and
one-dimensional labels. It returns `(gradient, hessian)` arrays with that same
two-dimensional shape. Each pair is the gradient and diagonal Hessian for one
row and class; a full cross-class Hessian matrix is not supported.

For ranking, the callback receives `(raw_margin, labels, group_ptr)`, where the
first two arrays are one-dimensional `float32` and `group_ptr` is a one-
dimensional `uint32` array of query offsets. It returns one-dimensional
per-row gradient and Hessian arrays. `weight` remains one value per query;
Rust applies that weight to the derivatives of every row in the query. Ranking
callbacks use the built-in `rank:*` metadata and cannot use the built-in
unbiased position correction. Scalar callbacks keep their existing two-array
contract. All kinds return unweighted derivatives with finite gradients and
finite, non-negative diagonal Hessians; Rust validates them and applies weights.

Training callbacks run in Python once per boosting round. Native validation,
sampling, tree construction, and margin accumulation remain in Rust. Callback
code is not compiled into the tree-building path.

### Prediction links

Custom-objective models can attach a shape-preserving prediction transform.

```python
model.set_prediction_link("sigmoid")  # built-ins: identity, sigmoid, exp, softmax

def link(raw_margin):
    return np.ascontiguousarray(raw_margin * np.float32(2))

model.set_prediction_link("double", callback=link)
```

The built-in links and named callbacks preserve `(n,)` for scalar output and
`(n, n_classes)` for multiclass output. A callback receives raw margins once
per prediction batch and must return a finite, C-contiguous `float32` NumPy
array of the same shape. `output_margin=True` and SHAP outputs bypass the link;
tree accumulation always uses raw margins. Built-in link names are stored in
model JSON. A named Python callable is not serialized: after loading a model,
bind the callback again with the exact stored name using
`set_prediction_link(name, callback=fn)`. Continuation carries link metadata;
a named callback must be rebound on the returned model. Transformed prediction
raises an error until the named callback is bound.

## Sample weights

Pass per-row weights with `weight=`. For ordinary regression and classification,
each row's weight scales its gradient and Hessian, so `min_child_weight` and
split gain use weighted sums. Weights also affect the quantile sketch used
for binning. For [ranking](#learning-to-rank), supply one weight per query
for array input or repeat the query weight on each row for file input.

```python
w_train = np.where(y_train == 1, 5.0, 1.0)   # e.g. up-weight the rare class
w_valid = np.where(y_valid == 1, 5.0, 1.0)

model = fb.train(
    {"objective": "binary:logistic", "eval_metric": "auc"},
    X_train,
    label=y_train,
    weight=w_train,
    num_boost_round=200,
    evals=[(X_valid, y_valid, w_valid, "valid")],
)
```

For Parquet and CSV input, `weight` names a column, which is excluded from the
features. File validation sets reuse the same label and weight column names.
Headerless CSV takes a zero-based column index, as `label` does:

```python
model = fb.train(params, "train.parquet", label="target", weight="w",
                 evals=[("valid.parquet", "valid")])
model = fb.train(params, "train.csv", label=4, weight=5, header=False)
```

Rules:

- Weights must be finite and non-negative. Keep row order fixed when
  comparing sampled runs. Removing a zero-weight row can change the row
  indices used for sampling.
- Supplying weights can change initialization even when every weight is `1`.
  For example, for labels `[4, 1, 3, 2]` and `quantile_alpha=0.5`, the
  default starting prediction is `2.5` without weights and `2.0` with unit
  weights. See [Quantile regression](#quantile-regression).
- For an average of per-row losses, the weighted metric is `sum(w * loss) / sum(w)`.
  Weighted binary `auc` uses `w * label` and `w * (1 - label)` as the
  positive and negative masses.
- CPU and exact GPU training preserve model identity with the same weights.
  Allow additional GPU memory for per-row weights in CUDA Fast mode.

FerrisBoost and XGBoost use different quantile sketches. Weighted bin
boundaries can differ on continuous features, and matching bins alone
does not guarantee identical models.

## Starting margins (`base_margin`)

`base_margin` gives every row its own starting raw margin, like XGBoost's
`DMatrix(base_margin=...)`. Training starts each row's prediction from it
instead of from `base_score`; an offset (log exposure for Poisson counts, the
output of an earlier model, ...) therefore enters the model without being a
feature.

```python
model = fb.train(
    {"objective": "count:poisson"},
    X_train, label=y_train, base_margin=np.log(exposure_train),
    evals=[(X_valid, y_valid, "valid")],
    base_margin_eval_set=[np.log(exposure_valid)],
    num_boost_round=100,
)
pred = model.predict(X_new, base_margin=np.log(exposure_new))
```

- Use shape `(n,)` or `(n, 1)` for one output, `(n, num_class)` for
  `multi:softprob` / `multi:softmax`, and `(n, len(quantile_alpha))` for
  multiple quantiles, in `quantile_alpha` order. Lists, pandas Series and
  PyArrow arrays work. Values are finite raw margins before any objective
  transform.
- It **replaces** the intercept; it is not added to it. As in XGBoost the
  intercept is still estimated from the labels (or taken from `base_score`) and
  stored in the model; the margin only changes where each row starts. A
  `predict` without `base_margin` therefore starts from that intercept, so give
  prediction the same kind of margin you trained with.
- Validation sets take `base_margin_eval_set`: a list parallel to `evals` with a
  margin or `None` per set.
- Prediction: `Model.predict(..., base_margin=)` for arrays, DataFrames and
  tables; `output_margin=True`, `iteration_range`, and the transformed output
  all apply on top of it. `pred_contribs` / `pred_interactions` put the margin
  in the bias column, as XGBoost does (rows still sum to the raw prediction);
  `pred_leaf` ignores it.
- For files, `base_margin` takes one column per output, in class or
  `quantile_alpha` order. Use a name or a list of names, or zero-based column
  indices for headerless CSV training. Training excludes these columns from the
  features, like `label` and `weight`. File validation sets read the same columns
  from their own files. `Model.predict` and `predict_to_parquet` read named margin
  columns alongside the features and require a model with feature names.

  ```python
  model = fb.train(params, "train.parquet", label="y", base_margin="offset",
                   evals=[("valid.parquet", "valid")])
  model.predict("new.parquet", base_margin="offset")
  ```
- With margins, CUDA exact training matches CPU training byte for byte.
  CUDA fast mode remains deterministic.
- GPU prediction accepts `base_margin` for arrays and files, with one value
  per row and output. This includes multiclass and multi-quantile models.
  Each row starts from its supplied margin and adds leaf values in tree
  order. CUDA scoring preserves the CPU result bit for bit. See
  [Selecting a prediction device](#selecting-a-prediction-device).

When comparing with XGBoost, supply the same starting margins to
`DMatrix(x, base_margin=...)`. Compare explanations against the raw margins
of the same model. Small floating-point differences are possible.

## Continue training (`init_model`)

Pass `init_model` to add boosting rounds to an existing model. FerrisBoost
also accepts `xgb_model` as an alias. Supply only one of the two arguments.

This example uses a single-output model without early stopping, so each
round adds one tree.

```python
params = {"objective": "reg:squarederror"}
first = fb.train(params, X, label=y, num_boost_round=100)
more = fb.train(params, X_new, label=y_new, num_boost_round=50, init_model=first)
assert more.num_trees == 150          # 100 old trees + 50 new ones

fb.train(params, X, label=y, num_boost_round=50, init_model="model.json")
```

`init_model` is a FerrisBoost `Model`, a path to a FerrisBoost **or XGBoost** model
JSON, or an `xgboost.Booster`. The model passed in is not modified.

- `num_boost_round` counts the **new** rounds (XGBoost 3.4.1 does the same); the
  result holds the old trees followed by the new ones.
- Training starts from the old model's prediction on the new training data and on
  every validation set, and keeps its `base_score` / per-class margins. A given
  `base_margin` replaces the old intercept (the start is `base_margin` plus the
  old trees, as in XGBoost). The old trees are scored on the raw feature values
  through their stored float thresholds, so they do not depend on bin boundaries.
- The bin boundaries of the new trees are sketched afresh from the new data
  (XGBoost does the same). Categorical features and multiclass models work; a
  model with stored category names codes the new data with them (see
  [Named categories](#named-categories)).
- With `fb.train`, omit `objective` and `num_class` together to inherit them
  from the model. Quantile models also inherit `quantile_alpha` when available.
  If supplied, it must match the original quantiles in order. Supply other
  objective-specific settings again. In particular, `reg:expectileerror`
  requires `expectile_alpha` on every call.
- A conflicting objective, class count, feature count, feature names,
  categorical feature types or explicit `base_score` raises `ValueError`.
  DataFrames and tables match columns by name in any order. NumPy arrays
  match columns by position.
- `evals_result` and the round numbers passed to callbacks cover the new rounds
  only. Early stopping reports `best_iteration` as the round in the **whole**
  model, so `predict(iteration_range=(0, best_iteration + 1))` is the best model,
  as in XGBoost. A `best_iteration` already stored in the continued model stays if
  early stopping is not used this time.
- Files work too (`fb.train(params, "more.parquet", label="y", init_model=m)`),
  also from an **XGBoost** JSON or `Booster`. File columns are bound to the model
  **by name**, so the model needs feature names: a FerrisBoost model trained from
  a DataFrame, table, Parquet or headered CSV has them, and so does an XGBoost
  model trained with `feature_names` (a DataFrame, or `DMatrix(feature_names=...)`).
  The file's column order is free; a missing feature column, or a surplus column
  other than the label / weight / `qid` / `base_margin` columns, is an error. An
  XGBoost model **without** feature names raises `ValueError` for file input: only
  a positional binding would be left, and that mis-scores silently when the file's
  columns are in another order. Continue it from an array (you own the column
  order), or set `feature_names` on the `Booster`, save it again and pass that.
  See [File prediction](#file-prediction) for column matching at prediction time.
- In scikit-learn, `fit(X, y, init_model=model)` (or `xgb_model=model`) accepts a `Model`,
  another estimator, a path or a `Booster`, and adds `n_estimators` new rounds.
  A classifier with no explicit `objective` uses the previous model's objective.
  Regressors and rankers default to `reg:squarederror` and `rank:ndcg`,
  respectively. Set `objective` explicitly when continuing a model trained with
  a nondefault objective.

On the same data, keep the row order, sampling settings and seed fixed.
FerrisBoost uses the absolute round for row and column sampling. Ranking
with `lambdarank_pair_method="mean"` also draws random seeds for pairs.
If the original fit used an explicit `base_score`, continuation can advance
that sequence by one extra draw and select different pairs from an
uninterrupted fit. With new data, the existing trees stay fixed and the
new trees use cuts from the new data.

CPU and exact GPU continuation use the same model semantics. CUDA fast
initializes device predictions from the old model's margins and stays
deterministic.

A model trained with `lambdarank_unbiased=True` cannot be continued, as in XGBoost; train it again from the start.

## Feature sampling

Three nested parameters follow XGBoost's `ColumnSampler`: `colsample_bytree`
draws a feature set once per tree, `colsample_bylevel` draws a subset of it for
each tree level (shared by all nodes of the level), and `colsample_bynode`
draws a subset of that for every node. Each stage keeps
`max(1, floor(rate * previous_count))` features, and the rates multiply:

```python
model = fb.train(
    {"objective": "binary:logistic", "colsample_bytree": 0.8,
     "colsample_bylevel": 0.7, "colsample_bynode": 0.5, "seed": 3},
    X, label=y, num_boost_round=100,
)
```

The draws are deterministic and depend only on `seed`, the tree number, the
depth, and the node number: thread count, column blocking, and CPU versus GPU
(`gpu_math="exact"`) do not change the model. The random sequence is
FerrisBoost's own, so for the same `seed` the chosen features are **not**
the same as XGBoost's (XGBoost's CPU and GPU sequences already differ from each
other); the semantics, counts, and nesting are the same. The same is true of
`colsample_bytree`.

`colsample_bylevel` and `colsample_bynode` only narrow the split search, as in
XGBoost. Use `colsample_bytree` to reduce input reads.

### Feature weights

`feature_weights` biases feature
sampling at any stage whose `colsample_*` rate is below `1`:

```python
weights = np.ones(X.shape[1], dtype=np.float32)
weights[:2] = [4.0, 0.2]
model = fb.train(
    {"objective": "binary:logistic", "colsample_bytree": 0.7,
     "feature_weights": weights},
    X, label=y, num_boost_round=100,
)
```

Pass either a nonempty positional vector with one finite, non-negative
`float32` weight per feature, or a dictionary from feature names to weights.
Named weights require a complete named schema; names omitted from the
dictionary default to `1`. Booleans (including NumPy booleans), nonnumeric
values, and all-zero weights are rejected. At least one weight must be
positive, even when every sampling rate is `1`.

At each stage whose rate is below `1`, zero-weight features are ineligible.
The stage selects without replacement
`min(max(1, floor(rate * incoming_count)), positive_count)` features. A rate
of `1` passes every incoming feature through, including zero-weight features,
so weights are not a global feature ban. The usual nesting and interaction
constraints still apply; their intersection can leave a leaf with no eligible
features.

Equal positive weights preserve seeded uniform sampling. Weighted sampling
can differ from XGBoost or across platforms. CUDA Fast results can also
differ from CPU results. Feature weights are training parameters
and are not stored in model metadata. For equivalent continued training, pass
the same weights and sampling parameters again.

### Gradient-based row sampling

`sampling_method="gradient_based"` changes how `subsample` chooses training
rows. The default, `"uniform"`, preserves the existing uniform row sampler.
Gradient-based sampling scores each row from its current gradient and Hessian
as `sqrt(g² + 0.1 h²)`, after sample weights have been applied once. The
constant `0.1` does not depend on `reg_lambda`. Rows with larger scores are
more likely to be sampled. Inclusion probabilities are normalized toward an
expected sample count of `min(subsample * row_count, nonzero_score_count)`;
the actual rows are selected independently from a deterministic hash of the
seed, tree, and row. Sampling is therefore repeatable, but the realized row
count can vary.

Nonzero probabilities are represented on a 53-bit grid and rounded down, with
at least one probability-grid slot for each nonzero score. Sampled gradients
and Hessians are scaled by the inverse of each row's actual inclusion
probability. Rows with zero score remain zero. Every row still receives a
prediction from each resulting tree, whether or not it shaped that tree.
`subsample=1` is an exact no-op for this method as well.

Gradient-based sampling works on CPU, CUDA Exact and Vulkan Exact, and on
CUDA Fast for supported objectives. Fast mode is repeatable, but its sample
can differ from CPU sampling. Set `subsample=1` to use all rows.
`fb.train`, sklearn estimators and file inputs forward the setting.
Continuation must use the same sampling parameters to reproduce an
uninterrupted run.

## Tree growth and feature interactions

`max_leaves` limits the total leaves per tree, including branches that stop
growing early. Its default, `0`, adds no leaf limit. A value of `1` produces a
root-only tree. `max_depth` is an independent limit, and `max_depth=0` also
produces a root-only tree. This also works with
[explicit Vulkan device quantization](#training-and-sampling).

`grow_policy="depthwise"` is the default. It grows one level at a time and
spends the remaining leaf budget in node order. Set
`grow_policy="lossguide"` (added in 0.1.1) to split the eligible leaf with the
highest gain across the tree. Equal gains go to the lower node ID.
Depthwise and loss-guided growth use the same split scoring and constraints.
Loss-guided growth works on CPU, Vulkan Exact and single-GPU CUDA Exact
and Fast, including streamed Parquet.
On CUDA, columns follow the residency plan and
rows stay on the device. Each split updates its children before the next
leaf is selected, so streamed columns may be read more often than during
depthwise growth.

```python
model = fb.train(
    {"objective": "binary:logistic", "grow_policy": "lossguide",
     "max_leaves": 16, "max_depth": 8},
    X_train, label=y_train, num_boost_round=100,
)
```

`grow_policy="symmetric"` (added in 0.1.1) applies the same split feature,
numeric threshold or category set, and missing-value direction to every
node at a level. Each candidate must satisfy the split constraints at every
leaf. FerrisBoost picks the candidate with the largest sum of leaf gains
and adds the level only if the total exceeds the sum of the per-leaf gain
floors, which account for `gamma` and numerical noise.
Node-level column sampling leaves only features sampled by every node eligible.
For categorical partition splits, candidate sets are generated from one category
ordering based on pooled statistics for the level.

Symmetric growth doubles the leaf count at each new level. It stops before a
level would exceed `max_leaves`, so `max_leaves=31` allows at most 16 leaves.
Symmetric growth works on CPU, Vulkan Exact and single-GPU CUDA Exact and
Fast, including streamed file inputs. [Vulkan device quantization](#training-and-sampling)
supports all three growth policies. All three use the same XGBoost-compatible
JSON tree format and predictors.

The same `grow_policy` values are available on sklearn estimators. In Rust, pass
`GrowPolicy::LossGuide` or `GrowPolicy::Symmetric` to
`train::train_weighted_with_grow_policy` (CPU),
`train::train_gpu_weighted_with_grow_policy` (CUDA) or
`vulkan::train_weighted_with_grow_policy` (Vulkan). Use `None` for unweighted
training. Import the enum as `ferrisboost::types::GrowPolicy`. Symmetric
growth requires one communication rank (`Comm::size() == 1`) and can use
multiple local CPU threads. The existing Rust training entry points default to
depthwise growth. Use the same growth parameters when
continuing training to reproduce an uninterrupted run.

`interaction_constraints` restricts which features may appear together along
a root-to-leaf path:

```python
model = fb.train(
    {"objective": "binary:logistic", "max_leaves": 16,
     "interaction_constraints": [[0, 1], [2, 3]]},
    X_train, label=y_train, num_boost_round=100,
)
```

Use zero-based feature indices. With named input, you can also use unique
column names and mix names and indices in the same group. Groups may overlap.
A path must remain within an original group containing all features
already used on that path. Features omitted from every group can only interact
with themselves. Reusing a feature is allowed. An empty outer list or `None`
disables constraints; empty inner groups and invalid feature references raise
an error. Duplicate entries are normalized in Rust.

Leaf limits and interaction constraints apply to numerical and categorical
splits and combine with column sampling and monotone constraints.

## Monotone constraints

`params["monotone_constraints"]` forces the model's prediction to move in one
direction along chosen features, as XGBoost's parameter of the same name does:
`1` means non-decreasing, `-1` non-increasing, `0` unconstrained.

```python
model = fb.train(
    {"objective": "binary:logistic", "monotone_constraints": (1, -1, 0)},
    X_train,
    label=y_train,
    num_boost_round=200,
)
```

Accepted forms, all with the same meaning:

- a tuple or list by feature position, e.g. `(1, -1, 0)`; a shorter list
  leaves the remaining features unconstrained, a longer one is an error;
- a string `"(1,-1,0)"`;
- a dict by feature name, e.g. `{"age": 1, "debt_ratio": -1}`, for Parquet,
  CSV with a header, or a PyArrow table. NumPy arrays and headerless CSV have
  no feature names, so use the positional form there.

Only the sign of each value matters (`2` behaves like `1`). All-zero
constraints are the same as no constraints, byte for byte.

The constraint applies to the whole model: for any fixed values of the other
features, predictions never decrease (or never increase) as a constrained
feature grows. Missing values follow each split's learned default direction
and are not ordered relative to real values.

Training enforces the constraints when selecting splits. Supply them
again when continuing training. Prediction requires only the fitted model.

## Missing values and the `missing` sentinel

`NaN` (and a Parquet / Arrow null, or an empty CSV field) is a missing value:
the row follows each split's learned default direction. If your data marks
missing values with a sentinel instead, declare it with `missing`, exactly like
XGBoost's `DMatrix(..., missing=...)` (default `NaN`):

```python
model = fb.train(
    {"objective": "reg:squarederror", "missing": -999.0},
    X, label=y,
    evals=[(X_valid, y_valid, "valid")],
)
pred = model.predict(X_test, missing=-999.0)     # pass the same value again
model.predict_to_parquet("test.parquet", "pred.parquet", missing=-999.0)
```

A feature value equal to `missing` is treated **exactly like `NaN`**, and `NaN`
stays missing as well. This holds in the training data and in every validation
set, and in prediction, for NumPy arrays, pandas DataFrames, PyArrow
tables and Parquet / CSV files (training converts any NumPy dtype to `float32`
first; prediction takes `float32` arrays). For files the Parquet and CSV readers apply the
sentinel while streaming, so nothing is materialized in Python. A NumPy array is
never modified: when some value equals the sentinel, one corrected float32 copy
is made inside the call.

What the sentinel does and does not touch:

- Sentinel values are skipped by the quantile sketch like `NaN`, so they never
  become a bin boundary or shift the cuts; the resulting model is
  bit-identical to training on the same data with the sentinel replaced by `NaN`.
- Only **feature** values are affected. Labels and the weight column are read as
  they are.
- Categorical features: as in XGBoost, `missing` is compared with the integer
  category codes too, so `missing=0` makes category code `0` a missing value.
  Choose a sentinel outside your code range (for example `-1`).
- The value is compared after conversion to `float32`, as in XGBoost.
- `missing` must be `NaN` or a finite `float32` value. `inf`, `-inf`,
  `numpy.finfo(numpy.float32).max` (which is reserved for split boundaries) and
  values that overflow `float32` raise `ValueError`. XGBoost accepts `inf` as a
  sentinel; FerrisBoost rejects it because infinite features are an error here.
  Features equal to `+/-inf` or `float32` max are still rejected when a
  sentinel is set.
- **The model does not store `missing`** (nor does XGBoost's JSON), so predict
  with the same `missing` you trained with; otherwise the sentinel is scored as
  an ordinary number. The scikit-learn estimators hold it as a constructor
  parameter and do this for you.
- A persistent Parquet `cache_path` is bound to the `missing` value it was
  built with; opening it with another value is an error rather than a silent
  reuse of bins built for a different sentinel.

## Categorical features

FerrisBoost splits categorical features the way XGBoost's `hist` method does.
A categorical feature holds **integer category codes**, one bin per code, and a
split sends a chosen set of categories to the right child and every other
category to the left.

```python
import numpy as np
import ferrisboost as fb

rng = np.random.default_rng(42)
features = rng.normal(size=(512, 4)).astype(np.float32)
features[:, 1] = rng.integers(0, 3, size=len(features))
features[:, 2] = rng.integers(0, 12, size=len(features))
labels = (features[:, 0] + (features[:, 1] == 2) > 0).astype(np.float32)

model = fb.train(
    {"objective": "binary:logistic", "max_cat_to_onehot": 4, "max_cat_threshold": 64},
    features,
    label=labels,
    feature_types=["q", "c", "c", "q"],  # "c" = categorical, "q" = numeric
    num_boost_round=100,
)
```

How a feature is declared:

- **`feature_types`** (`fb.train` argument): one `"c"` or `"q"` per feature, as in
  XGBoost's `DMatrix`. It works for NumPy arrays, PyArrow tables, and Parquet
  or CSV files. For files the list is positional over the feature columns (the
  label and weight columns are not features).
- **pandas `category` columns and PyArrow dictionary columns** are detected
  automatically when `params["enable_categorical"]` is `True`; without it they
  are rejected so a categorical column is never trained as one by accident.
  A category becomes its integer code (its position in the category list), and
  the category list is **stored in the model** (see *Named categories* below);
  missing values stay missing. Explicit `feature_types` can override detection
  but do not replace `enable_categorical=True`.
  Categories must be strings or integers, as in XGBoost; other category types
  (floats, booleans, ...) raise `ValueError`.
- **Parquet dictionary columns** are categorical automatically, unless an
  explicit `feature_types` says otherwise. A dictionary of **strings** is a
  named categorical feature (below). A dictionary of **integers** keeps its
  values as the category codes, as before (unlike an in-memory Arrow table, see
  *Integer dictionaries: Arrow tables and Parquet files* below). Other
  dictionary value types raise `ValueError` when the feature is categorical.
- **CSV columns** are categorical only when `feature_types` declares them
  `"c"`. A declared column of integers holds category codes; a declared column
  of text is a named categorical feature (see *CSV text columns* below).

Category codes must be integers in `0..=65533`, with `NaN` / null for a missing
value; negative, fractional, or larger values raise `ValueError`. One feature
can have at most 65,534 categories, because the two largest bins are reserved:
one for missing values and one for categories seen only at validation or
prediction time, which always go left, as in prediction. At validation and prediction time a fractional value is read as its integer part (`1.5` is category `1`), as in XGBoost; training data must hold whole codes. A feature
whose largest code is at most 253 is stored with one byte per value; a larger
code stores that feature (only) with two bytes per value. CPU and GPU training
support the full range. XGBoost allows codes up to 2^24.
Codes need not be contiguous, but each code up to the feature's largest costs one
histogram bin, so prefer compact codes.

Validation sets use the training codes. For integer codes, a code that never
appeared in training is "not in any set" and goes to the left child, as it does
in XGBoost. Named validation data (pandas, PyArrow, Parquet string
dictionaries, CSV text columns) is first re-coded by value onto the training
categories, and a category the training data did not have raises `ValueError`
(see *Named categories*). The rules for every input type are in
[How categorical input is coded](#how-categorical-input-is-coded).

### Named categories

When the input names its categories (pandas `category` columns, PyArrow
dictionary columns, Parquet string dictionaries, CSV text columns declared
`"c"`), the model stores one category list per feature, in XGBoost 3.x's `cats`
layout, and every later read re-codes by **value**:

- **Files stay streaming.** For Parquet the Rust reader collects the
  dictionaries while it streams the data (nothing is materialized in Python):
  each feature's list holds the values in the order they first appear in the
  rows (files in order, then rows), i.e. `pandas.unique` of the column;
  dictionary order and unused dictionary entries play no part, so the list does
  not depend on row groups, batching or thread count. Every file is coded onto
  that one list, so files with differently ordered dictionaries train on
  consistent codes. A plain string column declared `"c"` in
  `feature_types` works the same way, and so do CSV text columns (below). At
  most 65,534 categories per feature; more than 254 store the feature with two
  bytes per value, on CPU and GPU.
- **Validation sets and prediction** (`predict`, `pred_contribs`, `pred_leaf`,
  `predict_to_parquet`, CPU or GPU) re-code DataFrames, Arrow tables, Parquet
  and CSV files with the stored lists, so their categories may be listed in any
  order or be a subset. String and integer categories do not mix: the category
  data type must match the training data. NumPy input is taken as integer
  codes. A feature with integer categories looks up plain integer columns by
  value, from files, DataFrames and Arrow tables alike. A feature without a
  stored list (trained on integer codes) takes integer values as its codes,
  including the values of a pandas integer category or an Arrow integer
  dictionary, and a pandas string category or Arrow string dictionary by its
  codes. The
  full rules per input type are in
  [How categorical input is coded](#how-categorical-input-is-coded).
- **Unseen categories raise `ValueError`**, as in XGBoost: a validation or
  prediction row holding a category the model does not know is an error, not a
  silent left turn. The message names the column and the value, for example
  `feature column "city" holds the category "Oslo", which is not in the
  model's categories for this feature` (files) or `predict data column 'city'
  holds the category 'Oslo', which is not in the training categories`
  (DataFrames and Arrow tables). Dictionary entries no row uses are ignored, and
  a missing value (null, `NaN`, an empty CSV field) is never unseen.
- **Model JSON**: XGBoost 3.4.1 loads a FerrisBoost model with categories and
  re-codes DataFrames the same way; FerrisBoost loads an XGBoost model trained
  on pandas categories with its lists. `Model.get_categories()` returns them.
- **Continuation** (`init_model`) keeps the model's lists, as XGBoost does:
  named training and validation data are coded with them, and a category
  outside them raises `ValueError`. (When the new frame lists its categories in
  another order, XGBoost 3.4.1 trains the new trees on the frame's own codes;
  FerrisBoost re-codes by value, so old and new trees agree.)
- **Quantized cache**: a Parquet cache records the category lists; reusing it
  with other lists (for example a different `init_model`) is rejected.

#### CSV text columns

CSV has no types, so FerrisBoost infers each column's type from the first
10,000 records of every file. A column declared `"c"` in `feature_types` is
decided from **every** record of every training file instead, during the first
pass that also learns the categories: it is read as **text** (category names)
when any non-empty field is not a number, and then in every file, so one feature
never mixes codes and names; a declared column whose fields are all numbers
keeps them as category codes, without names, as before. Text columns that are
not declared `"c"` raise `ValueError`.

```python
# city,x1,label
# Oslo,3,0.5
# Lima,,1.0
# ,7,0.2        <- empty field: missing
model = fb.train(params, "train.csv", label="label", feature_types=["c", "q"])
model.get_categories()  # [['Oslo', 'Lima', ...], None]
```

- The list holds the values in order of first appearance in the rows (files in
  order, then rows), the same rule as Parquet string columns, independent of
  batching and thread count. Keep the same column types and category
  values when switching file formats.
- Fields are taken verbatim (no trimming; numbers, `true` or dates in a text
  column are the strings as written). Only an empty field is missing: `NA` or
  `null` are categories (`pandas.read_csv` reads them as missing by default).
- Validation and prediction files read every feature with string categories in
  the model as text, whatever their own fields look like: a file holding only
  `1` and `2` of the categories `["1", "2", "x"]` is coded by value, not as the
  codes 1 and 2. A model with **integer** categories (trained on pandas integer
  categories) re-codes CSV integers, and plain Parquet integer columns, by value
  too.
- Validation and prediction files read the categorical features of a model
  without category names (trained on integer codes) as codes from every
  record: a field that is not a number raises `ValueError` naming the file, the
  column, the value and its row.

#### Integer dictionaries: Arrow tables and Parquet files

An integer dictionary column trains differently in memory and in a file, but
is scored the same way:

| Input | Category list stored in the model | Codes trained on | Read by a model without a list for the feature |
|---|---|---|---|
| PyArrow table / record batch, integer dictionary | the dictionary values in dictionary order (chunks are unified first: the first chunk's dictionary, then values new in later chunks), with the dictionary's integer type, like a pandas integer category | dictionary indices | the dictionary **values** |
| Parquet file, integer dictionary | none (no `cats`) | the dictionary **values**, which must be codes in `0..=65533` | the dictionary **values** |

- An Arrow table's integer dictionary is a named categorical feature: later
  input is re-coded by value, so `[40, 3, 17]` and `[3, 17, 40]` dictionaries
  score alike, and the model's `cats` hold `[40, 3, 17]` as XGBoost writes them
  for the same pandas column.
- A Parquet file's integer dictionary trains exactly like a plain integer
  column declared `"c"`: the value `40` is category code 40. To get named
  integer categories from a file, train from the table in memory
  (`pq.read_table(path)`), or from pandas.
- String dictionaries follow the same split in ordering only: an Arrow table's
  list is its (unified) dictionary order, a Parquet file's list is the order of
  first appearance in the rows. Either way the codes are consistent and later
  input is re-coded by value.
- Prediction and validation re-code integer dictionaries by value when the
  model has integer categories for the feature. Without a list (a model
  trained on integer codes, NumPy codes or a Parquet integer dictionary), an
  Arrow table's integer dictionary is read by its **values**, exactly as the
  same column in a Parquet file: `[30, 10, 20]` and `[10, 20, 30]`
  dictionaries, any chunking, the Parquet file and the plain codes all score
  alike. The values are taken as codes under the usual prediction rules (a
  null index or entry is missing; a negative value, or one the feature never
  had in training, goes left at a categorical split). A string dictionary has
  no values such a model could look up and is read by its indices.

With fewer than `max_cat_to_onehot` categories (default 4), FerrisBoost
uses one-versus-rest splits. Otherwise it considers groups of categories.
`max_cat_threshold` (default 64) limits the search for grouped splits.
Large values of either setting can increase training time.

Regularization, sample weights, row and column sampling still apply.
Use monotone constraints on numeric features only.

Prediction handles category sets on every path (arrays, pandas / PyArrow, files,
`predict_to_parquet`, multiclass). Named input is re-coded by value with the
stored categories (see *Named categories*); the scikit-learn estimators do the
same. CUDA and Vulkan scoring support categorical splits. CUDA uses the
same category decisions as the CPU and returns bit-identical results. See
[Selecting a prediction device](#selecting-a-prediction-device).

Saved models use XGBoost's JSON layout (`split_type`, `categories`, the
`feature_types` list and, for named categories, `cats`) and load in XGBoost in
both directions. A loaded XGBoost
model may use category ids above 65533; prediction follows its sets, with
unknown or invalid values going left.

Categorical training works on CPU, both CUDA modes and Vulkan Exact.
Some GPU training runs also use the CPU for split selection. This includes
Vulkan training on features with many categories. The same category limits
apply across devices. Leave `cols_per_block` unset for automatic sizing.

## Learning to rank

`rank:ndcg`, `rank:pairwise` and `rank:map` train LambdaMART rankers with
XGBoost's semantics, parameter names and model JSON. The rows of one query
(search, user, session) form a **query group**; the model learns to order the
documents inside a group by relevance.

```python
import numpy as np
import ferrisboost as fb

# The rows in each dataset are sorted by query.
rng = np.random.default_rng(42)
qid = np.array([0] * 4 + [1] * 3 + [2] * 5)
qid_valid = np.repeat([3, 4], 4)
X = rng.normal(size=(len(qid), 3)).astype(np.float32)
X_valid = rng.normal(size=(len(qid_valid), 3)).astype(np.float32)
relevance = np.array([3, 1, 0, 2, 1, 2, 0, 4, 0, 1, 3, 2], dtype=np.float32)
relevance_valid = np.array([1, 2, 0, 3, 3, 1, 2, 0], dtype=np.float32)
model = fb.train(
    {"objective": "rank:ndcg", "eta": 0.1, "max_depth": 4,
     "eval_metric": "ndcg@5"},
    X, label=relevance, qid=qid, num_boost_round=200,
    evals=[(X_valid, relevance_valid, "valid")], eval_qid=[qid_valid],
    early_stopping_rounds=10,
)
scores = model.predict(X_valid)      # raw ranking scores, higher = more relevant
```

**Query groups.** Array inputs take `qid` (one query id per row, rows sorted by
it: every run of equal ids is one group) or `group` (the size of every group,
in row order); give one of them. Validation sets take `eval_qid` / `eval_group`,
lists parallel to `evals`. For Parquet and CSV files, `qid` is the **name of a
column** (the column index for a headerless CSV): it is excluded from the
features like `label`, and the validation files reuse it. The ids must be
non-decreasing along the rows (an unsorted `qid` is an error, not a silent
regrouping), and a group cannot be empty. A ranking objective without query
groups raises `ValueError` (XGBoost would treat the data as one group; here
the message asks for `qid=` / `group=`). Array inputs of other objectives
accept query groups too, as in XGBoost: they do not change training, but
`auc` and `aucpr` on data with groups are scored per group (see Metrics).

**Weights are per query group**, as in XGBoost: `weight` has one value per group
(not per row). For files, the weight column repeats the group's weight on every
row of the group (different values inside a group are an error). Group weights
also weight the quantile sketch of the bin boundaries, like row weights do.

**Objectives and parameters.** XGBoost's names and defaults:

| Parameter | Default | Meaning |
|---|---:|---|
| `lambdarank_pair_method` | `"topk"` | `"topk"`: every pair of a top-`k` document with a lower-ranked one, `k` = `lambdarank_num_pair_per_sample`. `"mean"`: sample `lambdarank_num_pair_per_sample` partners with a different label for every document |
| `lambdarank_num_pair_per_sample` | `32` (`topk`), `1` (`mean`) | Truncation level / number of sampled pairs; at least 1 |
| `lambdarank_normalization` | `True` | Normalize the gradient of each group (by `log2(1 + sum)` for `topk`, by the pair count for `mean`) |
| `lambdarank_score_normalization` | `True` | Divide the metric change by the score difference |
| `ndcg_exp_gain` | `True` | NDCG gain `2^label - 1` (labels must be integers in `[0, 31]`); `False` uses the label itself |
| `lambdarank_unbiased` | `False` | Unbiased LambdaMART: estimate the position bias of click data and divide it out of the pair gradients (see below) |
| `lambdarank_bias_norm` | `1.0` | Exponent control of the position-bias update: the ratios are raised to `1 / (1 + lambdarank_bias_norm)`; at least 0 |

`rank:map` needs binary labels (0 / 1). `rank:pairwise` optimizes the RankNet
pairwise loss without a metric weighting. Documents that share a label inside a
group form no pair; a group of one document or with equal labels contributes
nothing. `subsample` and `colsample_*` work as for every objective: rows are
sampled after the group gradients are computed.

With `lambdarank_pair_method="mean"`, the sampled pairs can differ between
operating systems even with the same seed. Saved models remain portable.

**Unbiased learning to rank.** With `lambdarank_unbiased=True` the rows of a
query group are taken to be in the order the documents were **displayed**, and
the labels to be clicks. Every round FerrisBoost estimates how likely a click
at each display position is (`ti+` for relevant documents, `tj-` for the
others, following the Unbiased LambdaMART paper and XGBoost) and divides these
position biases out of the pair gradients. Positions beyond
`lambdarank_num_pair_per_sample` (`topk`; at most 32 for `mean`) are not
tracked. The estimates are stored with the objective in the model JSON as
`ti+` / `tj-` (32-bit arrays, as in XGBoost); they do not change predictions.
CUDA Fast supports unbiased ranking. Its results can differ from Exact
mode and XGBoost, especially for extreme predictions. Non-finite gradients
or statistics raise an error.

**Metrics.** `ndcg`, `map` and `pre`, with XGBoost's syntax and values: `ndcg@k`
and `map@k` truncate at `k`, a trailing `-` (`ndcg-`, `ndcg@5-`) scores a group
without relevant documents as 0 instead of 1. An explicitly requested metric
without `@k` uses the first 32 items. `map` and `pre` need binary labels. The
default metric follows the pair method. With `topk`, it is `ndcg@k` for
`rank:ndcg` and `rank:pairwise` and `map@k` for `rank:map`, where `k` is
`lambdarank_num_pair_per_sample` (default `32`). With `mean`, the default
`ndcg` covers the whole list and the default `map` uses the first 32 items.
Early stopping maximizes these metrics. With group weights
the group scores are averaged with those weights. Ranking objectives accept
these metrics plus `auc` and `aucpr`, and the other ranking metrics are
rejected for other objectives.

`auc` and `aucpr` on data with query groups are computed **per group** and
averaged, as in XGBoost. `auc` counts every pair of a group ordered by label (1
when the scores keep the label order, 0.5 for tied scores, 0 otherwise; groups
with fewer than 3 documents are skipped), so it is not the pooled ROC AUC;
`aucpr` is the binary PR-AUC of each group (labels in `[0, 1]`; groups without a
positive or without a negative document are skipped). The group weight
multiplies both sides of the ratio of `auc`, so it only matters as 0. The mean
is over the groups that can be scored, and the value is `NaN` when none can.
Both work for early stopping. XGBoost uses the same per-group path for
`binary:logistic` whenever the validation data has `qid` / `group`, and so does
FerrisBoost (arrays only; the weights of that set must then be per group, which
`binary:logistic` cannot use, so such a set takes no weights).

**Starting score.** Without `base_score`, the estimate is one Newton step on the
objective's gradients at score 0, as in XGBoost; it is close to 0.

**scikit-learn.** `FerrisBoostRanker` (`XGBRanker`) takes `qid` or `group` in
`fit`, `eval_qid` / `eval_group` for `eval_set`, and also accepts a pandas
`qid` column in `X`. `sample_weight` is per group. `predict` returns the scores
and `score(X, y)` (with a `qid` column in `X`) returns the ranking metric.

```python
from ferrisboost.sklearn import FerrisBoostRanker

ranker = FerrisBoostRanker(n_estimators=200, learning_rate=0.1, max_depth=4)
ranker.fit(X, relevance, qid=qid, eval_set=[(X_valid, relevance_valid)],
           eval_qid=[qid_valid])
ranker.predict(X_valid)
```

XGBoost `rank:*` models load with `Model.load_model` (and FerrisBoost ones in
XGBoost); the objective parameters are stored in the model JSON. On the GPU,
`gpu_math="exact"` computes the group gradients on the host and stays
byte-identical to the CPU. CUDA `gpu_math="fast"` computes them on the device (see
[Train on GPU](#train-on-gpu)).

## Multiclass classification

Use `multi:softprob` or `multi:softmax` with `num_class`, the number of classes
(at least 2). Labels must be integers in `[0, num_class)`:

```python
rng = np.random.default_rng(3)
Xm = rng.normal(size=(6_000, 10)).astype(np.float32)
score = Xm[:, 0] - Xm[:, 1] + rng.normal(scale=0.5, size=6_000)
ym = np.digitize(score, [-1.0, 0.0, 1.0]).astype(np.float32)   # classes 0..3

model = fb.train(
    {"objective": "multi:softprob", "num_class": 4, "max_depth": 4, "eta": 0.2},
    Xm[:5_000],
    label=ym[:5_000],
    num_boost_round=100,
    evals=[(Xm[5_000:], ym[5_000:], "valid")],   # default metric: mlogloss
    early_stopping_rounds=10,
)
```

Each boosting round builds `num_class` trees, one per class, as XGBoost does.
`model.num_trees` therefore counts trees, not rounds, and equals
`num_class` times the number of rounds. Row and column sampling are drawn per
tree. Sample weights, `monotone_constraints`, `alpha`, `max_delta_step`, GPU
training, and file input work as for the other objectives;
`scale_pos_weight` is ignored.

The default `base_score` is a per-class margin computed from the log of the
(weighted) class frequencies. An explicit `base_score` is a margin that is
used for every class.

Metrics are `mlogloss` (the default) and `merror`; no other metric is
accepted for a multiclass objective.

### Multiclass prediction

| Call | Shape and meaning |
|---|---|
| `predict(X)` with `multi:softprob` | `(n, num_class)` class probabilities |
| `predict(X)` with `multi:softmax` | `(n,)` predicted class index, as `float32` |
| `predict(X, output_margin=True)` | `(n, num_class)` raw margins for either objective |

```python
proba = model.predict(Xm[5_000:])                      # shape (1000, 4)
labels = proba.argmax(axis=1)
margins = model.predict(Xm[5_000:], output_margin=True)
```

`n_trees` counts trees, so truncating to the early-stopping round takes
`num_class` trees per round:

```python
best = model.predict(
    Xm[5_000:],
    n_trees=(model.best_iteration + 1) * 4,   # num_class = 4
)
```

File prediction works as for single-output models:
`model.predict("test.parquet")` returns the same arrays. `predict_to_parquet`
writes one column per class named `prediction_0`, `prediction_1`, ... for
`multi:softprob` and for `output_margin=True`, and a single class-index column
(named by `prediction_column`) for `multi:softmax`:

```python
model.predict_to_parquet("test.parquet", "proba.parquet")
# columns: prediction_0, prediction_1, prediction_2, prediction_3
```

Limitations in this version:

- The lower-level `predict_array()` method rejects multiclass models; use
  `predict()`.

`predict_to_parquet` scores multiclass outputs in bounded batches and
preserves row order. See [file prediction](#file-prediction) for memory use
with `base_margin`.
Choose a new `.parquet` or `.pq` path. The method refuses to overwrite
an existing file and removes partial output if prediction fails.

### Multiclass models and XGBoost

Multiclass models are saved with `num_class`, per-tree class ids, and a vector
`base_score`, and are exchanged with XGBoost in both directions: XGBoost loads
a FerrisBoost multiclass model, and FerrisBoost loads one trained by XGBoost.

## scikit-learn estimators

Install scikit-learn separately with `python -m pip install scikit-learn`.
FerrisBoost provides estimators for classification, regression and ranking.
Each follows the corresponding XGBoost estimator interface.

| XGBoost | FerrisBoost |
|---|---|
| `xgboost.XGBClassifier` | `ferrisboost.FerrisBoostClassifier` |
| `xgboost.XGBRegressor` | `ferrisboost.FerrisBoostRegressor` |
| `xgboost.XGBRanker` | `ferrisboost.FerrisBoostRanker` |

scikit-learn is optional. FerrisBoost imports it when an estimator is first
accessed.

```python
from ferrisboost.sklearn import FerrisBoostClassifier

clf = FerrisBoostClassifier(
    n_estimators=500, learning_rate=0.1, max_depth=6,
    early_stopping_rounds=20, eval_metric="logloss",
)
clf.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
proba = clf.predict_proba(X_valid)        # (n, 2); (n, K) for multiclass
labels = clf.predict(X_valid)
print(clf.best_iteration, clf.evals_result()["validation_0"]["logloss"][-1])
clf.save_model("clf.json")                # XGBoost-compatible JSON
```

- Pass options after `X, y` to `fit` by keyword. All three estimators accept
  `sample_weight`, `base_margin`, `eval_set`, `sample_weight_eval_set`,
  `base_margin_eval_set`, `verbose` and either `init_model` or its alias
  `xgb_model`. The ranker also accepts `qid`, `group`, `eval_qid` and
  `eval_group`. See [learning to rank](#learning-to-rank).
- All three provide `predict`, `apply`, `get_params` and `set_params`.
  Only the classifier provides `predict_proba`. Constructor
  parameters use XGBoost's names (`n_estimators`, `learning_rate`, `max_depth`,
  `subsample`, `colsample_by*`, `reg_alpha`, `reg_lambda`, `n_jobs`,
  `random_state`, `eval_metric`, `early_stopping_rounds`, ...) plus FerrisBoost's
  `device`, `gpu_math`, `gpu_memory_budget`, `device_quantize`, `cols_per_block`,
  `quantile_alpha`, `tweedie_variance_power`, `huber_slope`, and `importance_type`.
  `None` means use FerrisBoost's default. Use `fb.train` for the CUDA controls
  `resident_blocks`, `hist_streams` and `hist_nodes_per_batch`.
- `predict`, `predict_proba` where available, and `apply` use the estimator's
  `device`. For CUDA, use ordinal 0 for [SHAP and leaf indices](#shap-on-the-gpu).
  For Vulkan, see [Estimators and SHAP](#estimators-and-shap).
- Set `grow_policy="depthwise"`, `"lossguide"`, or `"symmetric"` on the
  estimator. `None` uses depthwise growth. Estimators restored from a 0.1.0
  pickle use this default on their next fit. Their fitted model and predictions
  are preserved.
- `missing` (default `NaN`) is a constructor parameter as in XGBoost. It is
  applied to the training data, every `eval_set`, and to `predict`,
  `predict_proba`, and `apply`, so a fitted estimator always uses the value it
  was trained with. After `load_model`, give the same `missing` to the
  constructor (the model file does not store it). See
  [Missing values](#missing-values-and-the-missing-sentinel) for the rules.
- Categorical features: `enable_categorical`, `feature_types`,
  `max_cat_to_onehot`, and `max_cat_threshold` are constructor parameters that
  go to `ferrisboost.train`. pandas `category` columns and PyArrow dictionary
  columns work in `fit`, `eval_set`, `predict`, `predict_proba`, and `apply`,
  with `feature_names_in_` set as for any frame, and are coded as
  `ferrisboost.train` and `Model.predict` code them (see
  [How categorical input is coded](#how-categorical-input-is-coded); a model
  fitted on plain arrays reads a pandas integer category or an Arrow integer
  dictionary by its values);
  with `enable_categorical=False` such a column in `fit` raises
  `ValueError`. The training categories are stored in the booster and later
  frames are re-coded by value, so a different category order is harmless; a
  category unseen in training raises `ValueError`, as in XGBoost. A model
  restored with `load_model` keeps its categories. Each fresh `fit` learns a
  new category state and does not reuse lists from a previous fit; use
  `init_model` to continue from that model and its categories.
  For plain arrays, mark categorical columns with `feature_types=["c", "q", ...]`.
  `GridSearchCV`, `cross_val_score`, and `clone` work with categorical frames.
- `apply(X, iteration_range=None)` returns the leaf node reached in every tree,
  like `XGBModel.apply`: a `float32` array of shape `(n_samples, n_trees)` (a
  multiclass model has `num_class` trees per boosting round). Without
  `iteration_range`, a model trained with early stopping uses its
  `best_iteration`. It uses `Model.predict(..., pred_leaf=True)`.
- Binary classification uses `binary:logistic`; more than two classes switch to
  `multi:softprob` (or `multi:softmax` if you ask for it) and set `num_class`.
  Labels can be any sortable class values; they are encoded internally and
  `classes_` keeps the originals (XGBoost requires `0..K-1`; for such labels
  the behavior is the same).
- After early stopping, `predict` / `predict_proba` use trees up to
  `best_iteration` automatically, as XGBoost's sklearn layer does (the raw
  `Model.predict` still uses all trees). `early_stopping_rounds` requires an
  `eval_set`.
- `evals_result()` is keyed `validation_0`, `validation_1`, ...
  `feature_importances_` is `Model.get_score(importance_type)` normalized to sum
  to 1 over all input features (`importance_type` defaults to `gain`, as in
  XGBoost). `verbose` defaults to `False` (set it to see the validation metrics
  per round).
- `score(X, y)` reports accuracy for classification and R² for ordinary
  regression. Survival models return the negated loss (`-NLL`, higher is
  better). For ranking, include a `qid` column in `X`. The ranker uses the
  last evaluation metric or its configured objective's default. Loading a
  model does not restore the ranker's constructor settings. For example,
  specify `eval_metric="map"` to score a loaded model with MAP.
- `get_ferrisboost_params()` returns the training parameter dictionary
  derived from the estimator settings. `get_num_boosting_rounds()` returns
  the requested number of rounds (100 when `n_estimators=None`).
- After fitting, `get_booster()` returns the underlying `Model`. Calling
  it before fitting raises `NotFittedError`. `n_estimators_` counts the
  rounds stored in the model, including rounds after `best_iteration`.
  It can differ from both the requested count and the number used by
  `predict`. For multiclass and multi-quantile models each round adds
  one tree per output.
- `save_model(fname)` writes the booster as XGBoost-compatible JSON.
  `load_model(fname)` loads it into an existing estimator and returns
  that estimator. `from_file(fname, **params)` constructs one and loads
  the booster. JSON does not store the classifier's original class labels.
  After loading, `classes_` contains indices starting at zero. Keep the
  original label mapping when using nonnumeric or nonconsecutive labels.
  Loading a named booster restores `feature_names_in_`. Loading a
  positional booster clears feature names left by an earlier fit.
  Use the classifier, regressor or ranker that matches the saved
  objective. The regressor also accepts survival models.
- When continuing a classifier from a fitted estimator, supply the
  same set of class labels. Changing labels while keeping the same
  number of classes raises `ValueError`. When the starting point is a
  booster or JSON file, keep the original label encoding yourself.
- `fit(..., base_margin=, base_margin_eval_set=, init_model=)` and
  `predict` / `predict_proba(..., base_margin=)` follow XGBoost; see
  [Starting margins](#starting-margins-base_margin) and
  [Continue training](#continue-training-init_model).
- Not supported: `booster=` and `tree_method=`.
  `sample_weight` follows FerrisBoost's weighted-sketch semantics, so a weight of
  `k` is not the same as repeating a row `k` times.

## Custom callbacks

A callback receives the zero-based round index and the metrics for that round.
Return `True` to continue or `False` to stop training:

```python
def monitor(round_index, metrics):
    if "valid" in metrics:
        print(round_index, metrics["valid"])
    return round_index < 49

model = fb.train(
    {"objective": "binary:logistic"},
    X_train,
    label=y_train,
    num_boost_round=500,
    evals=[(X_valid, y_valid, "valid")],
    callbacks=[monitor],
)
```

Exceptions raised by callbacks propagate to the caller. The main training loop
releases Python's GIL; it reacquires the GIL when invoking a Python callback.

## Train from Parquet or CSV

Pass the file path as `data` and the label column name as `label`:

```python
model = fb.train(
    {
        "objective": "binary:logistic",
        "max_depth": 6,
        "eta": 0.1,
        "nthread": 0,
    },
    "train.parquet",
    label="target",
    num_boost_round=100,
)
```

The format is inferred from the file extension. Supported extensions are
`.parquet`, `.pq`, `.csv`, and `.csv.gz`.

For several files, pass a directory, a glob such as `"data/*.parquet"`, or
a nonempty list or tuple of path specifications. Directory searches are
nonrecursive. Wildcards (`*`, `?`) apply only to the file name. An empty
match raises an error.
FerrisBoost removes duplicate paths and sorts the files lexicographically.
Use one format per input. You can mix `.csv` and `.csv.gz` files.

```python
# Pass a list of files, a directory path, or a glob pattern
model = fb.train(
    {"objective": "binary:logistic", "eta": 0.1},
    ["part_0.parquet", "part_1.parquet"],  # or "data/partitions/" or "data/*.parquet"
    label="target",
    num_boost_round=100,
)
```

CSV files without a header use positional mode (`header=False`) with a zero-based integer index for `label`:

```python
# Train from headerless CSV with label at column index 4:
model = fb.train(
    {"objective": "binary:logistic", "eta": 0.1},
    "train.csv",
    label=4,
    header=False,
    num_boost_round=100,
)
```

All supported numeric file columns use the same training precision boundary:
FerrisBoost converts Arrow/Parquet `float64`, CSV numeric values, and integer
values to `float32` before building quantization cuts. Parquet null/`NaN` and
empty CSV fields then use the same missing-value path. Consequently, file input does not retain full
`float64` distinctions below `float32` precision; convert or rescale upstream
if those distinctions are significant. Parquet, CSV, and CSV.gz apply this
conversion identically.

File loading uses `ingest_threads=0` (system-adaptive auto) by default,
independently of training `nthread`. Auto respects process CPU affinity/cgroup
limits, available work, and memory safety bounds. Readers preserve file and row
order for Parquet, CSV, and CSV.gz inputs.

Each file-backed validation entry takes one path specification and a name,
for example `evals=[("valid/*.parquet", "valid")]`. Use a single file,
directory or glob in each entry. A list of paths inside an entry is
unsupported. Validation and training must use the same format (Parquet
or CSV, including CSV.gz). Validation reuses the
training selectors for labels or AFT bounds, weights, query IDs and starting
margins. Feature columns are matched to the training features by
name, so their order may differ, but a validation file with missing or extra
feature columns is rejected. Headerless CSV files are matched by position.

```python
history = {}

model = fb.train(
    {"objective": "binary:logistic", "eta": 0.1},
    "train.parquet",
    label="target",
    num_boost_round=500,
    evals=[("valid.parquet", "valid")],
    early_stopping_rounds=20,
    evals_result=history,
)
```

Parquet is the preferred large-data input. FerrisBoost quantizes it once into
column blocks and then trains from the quantized cache. CSV cannot project
individual column blocks efficiently, so it is fully quantized in memory.

## Control the Parquet quantized cache

Cache settings belong in the parameter dictionary.
Starting in 0.1.0, the cache options also support multi-file Parquet
training supplied as a list, directory, or glob.

`cache_budget_bytes` limits how much quantized feature-block data may remain
in memory (one byte per value, two for features with more than 255 bins or
categorical codes above 253). If the payload exceeds the budget, FerrisBoost
stores the quantized cache on disk. With multiple files, it writes one feature
block at a time.

```python
model = fb.train(
    {
        "objective": "binary:logistic",
        "cache_budget_bytes": 2 * 1024**3,
    },
    "train.parquet",
    label="target",
    num_boost_round=100,
)
```

Use zero to force quantized feature blocks to spill:

```python
params = {
    "objective": "binary:logistic",
    "cache_budget_bytes": 0,
}
```

When the parameter is omitted, ordinary multi-file Parquet training stays on
the in-memory quantization route. For supported cache-enabled inputs, the
automatic budget is half of Linux `MemAvailable`, with a 4 GiB fallback if
that value cannot be read.

Use `cache_path` to persist and reuse the quantized training cache across
processes:

```python
from pathlib import Path

params = {
    "objective": "binary:logistic",
    "cache_path": Path("./ferrisboost-cache"),
}

first = fb.train(params, "train.parquet", label="target", num_boost_round=100)
second = fb.train(params, "train.parquet", label="target", num_boost_round=100)
```

The second call can reuse cuts and quantized blocks. This works for a single
Parquet file and for multiple Parquet files supplied as a list, directory, or
glob. Cache metadata is checked;
incompatible settings such as a different `max_bin`, `missing`, or set of
categorical features (from `feature_types` or dictionary columns) are rejected
rather than silently reused.

The budget applies to the in-memory quantized feature-block cache. It does not
cap total process RSS, which also includes runtime, metadata, and other
temporary allocations, and it does not control GPU residency or VRAM use.

`cache_path` applies only to the training data. Validation inputs reuse the
training cuts and do not read from or write to the training cache directory.

Which inputs support these options:

| Training input | `cache_path` / `cache_budget_bytes` |
|---|---|
| One Parquet file (also a directory or glob that matches exactly one file), CPU or GPU, with or without validation sets or `init_model` | Supported |
| Several Parquet files (a list, directory, or glob) | Supported. The cache moves to disk when the payload exceeds the budget. |
| CSV (one or several files, with or without a header) | Unsupported; CSV is quantized in memory |
| numpy, pandas, PyArrow `Table` / `RecordBatch` / `RecordBatchReader` | Unsupported; these inputs are already in memory |

The scikit-learn estimators train on in-memory data and do not take these
options. Multi-file Parquet with no cache options and CSV are quantized once
and held in memory.

## Train from PyArrow

PyArrow is optional, and Arrow table training, evaluation, and prediction work
without pandas installed; the Arrow input path does not import pandas.

PyArrow `Table`, `RecordBatch`, and `RecordBatchReader` inputs are accepted with labels supplied
separately:

```python
import pyarrow as pa

table = pa.table({
    "f0": X[:, 0],
    "f1": X[:, 1],
    "f2": X[:, 2],
})

model = fb.train(
    {"objective": "binary:logistic"},
    table,
    label=y,
    num_boost_round=50,
)
```

The current Python wrapper materializes PyArrow columns into a contiguous
NumPy `float32` matrix. For data that should not be fully materialized, use the
Parquet path API instead.

## Train from pandas

A pandas `DataFrame` is accepted as `data`, with the labels supplied
separately. Columns are converted to `float32` (nullable values become `NaN`),
and `category` columns are trained as categorical features when
`params["enable_categorical"]` is `True` (see
[Categorical features](#categorical-features)). DataFrames and PyArrow tables
preserve unique feature names in the model. FerrisBoost uses these names to
align validation and prediction columns and resolve a `monotone_constraints`
dictionary. Plain NumPy matrices use column positions. Non-categorical pandas columns must
convert to `float32`. This includes strings representing numbers.

```python
model = fb.train(params, df[feature_columns], label=df["target"].to_numpy(),
                 num_boost_round=100)
```

## Train on GPU

Set `device` in the parameter dictionary passed to `fb.train`. The default
is `"cpu"`. CUDA uses one NVIDIA GPU per training run. For one or more
local Vulkan adapters, see [Vulkan training and GPU prediction](#vulkan-training-and-gpu-prediction).

### CUDA training

A CUDA-enabled build requires an NVIDIA GPU with compute capability 7.5 or
newer (Turing or later). Use `"cuda"` for ordinal 0 or `"cuda:N"` for one
visible CUDA ordinal. For example, `"cuda:1"` selects the second visible GPU.
`fb.train` also accepts `"gpu"` as an alias for `"cuda"`. Prediction
rejects `"gpu"`. Use `"cuda"` or `"cuda:N"` for scikit-learn estimators.

```python
model = fb.train(
    {
        "objective": "binary:logistic",
        "device": "cuda",  # or a specific ordinal: "cuda:0", "cuda:1"
        "max_depth": 6,
        "eta": 0.1,
    },
    "train.parquet",
    label="target",
    num_boost_round=100,
)
```

CUDA automatically adapts to the input and available GPU memory. Leave the
memory settings unset for automatic selection.

- **`gpu_memory_budget`** sets the training budget in bytes. Other allocations
  can raise total GPU usage above this value. An explicit `cols_per_block`,
  `hist_streams` or `resident_blocks` setting that cannot fit an explicit
  budget raises `ValueError`. Reduce the setting or use automatic selection.
- **`gpu_math`**: `"exact"` (default) produces a byte-by-byte exact model
  matching CPU training. `"fast"` is deterministic, but CPU and GPU models are
  not guaranteed to be bit-identical; FerrisBoost does not promise universal
  parity with XGBoost GPU training.
- **Objectives.** CUDA Exact supports all built-in objectives. CUDA Fast
  excludes both survival objectives and requires `device_quantize=True`
  (the CUDA default). [Custom objectives](#custom-objectives) run their
  Python callbacks on the CPU in either mode.
- **Ranking on the GPU**. CUDA exact matches the CPU model byte for byte.
  CUDA fast supports `topk`, `mean` and `lambdarank_unbiased=True`. Results
  are repeatable but can differ from CPU results. Very large query groups
  can raise an error. Saved models include any learned position biases.
- **GPU memory in fast mode** varies with the row count, sample weights,
  query groups, and number of classes or quantiles.
- **Column sampling**. Both CUDA modes support per-level and per-node
  sampling. With symmetric growth, these options use CPU split search.
- **Categorical features** work in both CUDA modes. See
  [Categorical features](#categorical-features).
- **`device_quantize`**: `True` (default) performs fixed-point gradient and
  Hessian quantization on the GPU. Feature binning runs on the CPU.
- **`hist_nodes_per_batch`** sets the maximum number of nodes CUDA processes together.
  Leave it unset for automatic selection. Set `1` to disable batching or
  `2` through `32` to specify an upper bound.
- **`hist_streams`** accepts `1` or `2` to override automatic CUDA staging.
- **`max_depth`** supports depths from 0 to 14.

### What runs where

Training and prediction select devices independently. Both GPU backends can
use the CPU for part of training. Python callbacks and feature binning run
on the CPU. See [prediction devices](#selecting-a-prediction-device) for
scoring defaults and [GPU explanations](#shap-on-the-gpu) for device limits.

Requesting CUDA on a build without CUDA support raises an error.
The maximum training depth is 14 on CPU, CUDA and Vulkan.

### List available GPUs

`fb.list_gpus()` returns one dictionary per GPU visible to the installed
CUDA or Vulkan backend. Call it before choosing a device. The two drivers
can assign different indices to the same GPU.

```python
import ferrisboost as fb

for gpu in fb.list_gpus():
    print(gpu["name"], gpu["cuda"], gpu["vulkan"])
```

| Key | Value |
|---|---|
| `name` | Display name reported by the driver. Several GPUs may have the same name. |
| `cuda` | CUDA selector such as `"cuda:0"`, or `None`. |
| `vulkan` | Vulkan selector such as `"vulkan:1"`, or `None`. |

The query skips unavailable backends and Vulkan CPU adapters. It returns
`[]` if neither backend reports a GPU. The same card can appear in two
rows if the drivers cannot uniquely match it. Use the selector strings
directly in `params["device"]` for training or `device=` for prediction.
Do not use the row number as a device index. A listed device may still
lack a capability or the memory needed by a particular model.

### Vulkan training and GPU prediction

**Vulkan support is experimental in 0.2.1.post1.** See [GPU requirements](#gpu-requirements)
for hardware and driver prerequisites. Training supports only `gpu_math="exact"`,
the default.
For `gpu_math="fast"`, use [CUDA](#cuda-training).

A separate Vulkan Fast mode did not deliver consistent performance
gains across workloads.

| Operation | Vulkan support |
|---|---|
| [Training and sampling](#training-and-sampling) | `fb.train` and scikit-learn estimators support Exact training, including survival objectives, validation, early stopping and continuation. Python callbacks run on the host. |
| [GPU memory](#gpu-memory-for-vulkan-training) | Columns can stay on the GPU or stream in blocks. Each selected adapter has its own budget. |
| [Repeated training](#repeated-vulkan-training) | `fb.vulkan_training_session()` can reuse a device across sequential single-device fits. |
| [Prediction](#prediction-on-vulkan) | `Model.predict` returns scores, raw margins, leaf indices, SHAP contributions or interactions. `Model.predict_to_parquet` writes scores or margins. |
| [Estimators and SHAP](#estimators-and-shap) | `predict`, `predict_proba` where available, and `apply` use the estimator's Vulkan selector. |
| [Rust without Python](#rust-without-python) | Enable the `vulkan` Cargo feature for training, dense prediction and file prediction. |

`fb.vulkan_devices()` returns a list of dictionaries. Each contains the
adapter's `index`, `name`, numeric Vulkan device `type` and `vendor_id`.
Unlike [`fb.list_gpus()`](#list-available-gpus), this function can also
report Vulkan CPU devices. Enumeration alone does not check that a given
fit will run within the adapter's memory and compute limits.

```python
import ferrisboost as fb

for adapter in fb.vulkan_devices():
    print(adapter["index"], adapter["name"])

device = "vulkan"  # Or "vulkan:0,1" if both indices are listed.
model = fb.train(
    {"device": device, "gpu_math": "exact", "objective": "binary:logistic"},
    "train.parquet", label="target", num_boost_round=3,
)
scores = model.predict("valid.parquet", device=device)
leaves = model.predict("valid.parquet", device=device, pred_leaf=True)
```

`"vulkan"` selects a discrete GPU if available. Otherwise it selects the
first compatible compute adapter, which can be a software device. To
select a GPU explicitly, use a `"vulkan:N"` selector from `fb.list_gpus()`.
For multiple GPUs, use a comma-separated list of distinct local indices
such as `"vulkan:0,1"` for several adapters in one process. These adapters
can be from different vendors on the same host. Use the indices reported
by `fb.vulkan_devices()`. CUDA ordinals can differ.
Use one backend per call. You can save the model and load it on a different
backend.

#### Training and sampling

Feature binning runs on the host. Use `device_quantize` to choose where
FerrisBoost quantizes gradients and Hessians in Exact mode.

| `device_quantize` | Behavior on Vulkan |
|---|---|
| Omitted or `None` | Let FerrisBoost choose based on the input, device capabilities and available memory. |
| `False` | Quantize on the host. |
| `True` | Require GPU quantization. An unsupported request raises an error. |

For automatic selection, omit `device_quantize` or set it to `None`.
The string `"auto"` is invalid. If a selected Vulkan GPU lacks double-precision
shader support (FP64), automatic mode allows CPU quantization while the GPU
can still perform other supported training steps.

For `device_quantize=True`, select one or more local Vulkan adapters, for
example `device="vulkan:0,1"`, and set `max_depth` from 0 through 14.
Every selected GPU must support double-precision shaders (FP64), meet the
compute limits for the workload and have enough memory for the row buffers
and at least one working block of columns. If any GPU cannot meet
the request, training raises an error. Leave the option unset to allow CPU
quantization. See [GPU memory](#gpu-memory-for-vulkan-training).

This option applies to gradients and Hessians. It does not move feature
binning or Python callbacks to the GPU. Some training steps can still use
the CPU, including split selection for [high-cardinality categorical
features](#categorical-features).

You can combine explicit device quantization with these training options.

- Numeric and categorical features work with `depthwise`, `lossguide` and
  `symmetric` growth. You can set monotone and interaction constraints,
  L1 regularization (`alpha`) and `max_delta_step`.
- Use `colsample_bytree`, `colsample_bylevel` and `colsample_bynode` to
  sample columns. For rows, choose `sampling_method="uniform"` or
  `"gradient_based"` and set the rate with `subsample`.
- Single- and multi-output training includes multiclass classification and
  multi-quantile regression. For [custom objectives](#custom-objectives),
  Python computes gradients and Hessians on the host. With
  `device_quantize=True`, the GPU then quantizes them. With automatic
  selection, quantization can run on the host or the GPU.

#### GPU memory for Vulkan training

By default, FerrisBoost estimates the available memory and uses
column-first streaming when the data does not fit on the GPU.
To reserve memory for other work, set `gpu_memory_budget` to a positive
number of bytes. For example, `gpu_memory_budget=512 * 2**20` limits
live training buffers to 512 MiB **on each selected GPU**. Devices do
not share a pooled budget. Driver allocations can raise total GPU
memory usage above this limit.

Leave `cols_per_block` unset for automatic sizing. If a block is too large,
reduce `cols_per_block` or increase the budget when possible. The CUDA
settings `hist_nodes_per_batch`, `hist_streams` and `resident_blocks` are
validated but have no effect on Vulkan training.

#### Repeated Vulkan training

Use `fb.vulkan_training_session()` in Python to reuse one compatible GPU
across sequential fits on the calling thread. Each fit starts with fresh
data and model state. To add rounds to a fitted model, use
[`init_model`](#continue-training-init_model). Leaving the scope releases
the idle device.

```python
params = {"device": "vulkan", "objective": "binary:logistic"}
with fb.vulkan_training_session():
    first = fb.train(params, x_train, label=y_train, num_boost_round=20)
    second = fb.train(params, x_other, label=y_other, num_boost_round=20)
```

Changing the GPU, budget or workload can prevent reuse. The session leaves CPU, CUDA and multi-device fits
unchanged. Keep the scope on one thread and finish it before forking a
process. Do not start a fit from a callback. Nested sessions raise
`RuntimeError`. A failed fit discards its borrowed device. A subsequent
fit can open a fresh one.

#### Prediction on Vulkan

`Model.predict` and `Model.predict_to_parquet` default to CPU scoring.
Pass a Vulkan selector as `device` for scores or raw margins. Each selected
adapter must hold the model and at least one row of input and output.
Predictions preserve input order across adapters.

Use `model.predict(data, device="vulkan", pred_leaf=True)` for one tree-local
node index per row and tree. For contributions and interactions, use the
[SHAP options](#estimators-and-shap) with `Model.predict` on arrays or files.
`predict_to_parquet` writes only scores or margins.

#### Estimators and SHAP

`FerrisBoostClassifier`, `FerrisBoostRegressor` and `FerrisBoostRanker`
accept `gpu_memory_budget` (positive integer bytes) and `device_quantize`
(`None`, `True` or `False`), alongside `gpu_math` and `cols_per_block`.
Use `reg_alpha` for `alpha` in an estimator. `predict`, `predict_proba` where
available, and `apply` use the configured backend. `n_jobs` also sets the
prediction thread count.

Estimator `predict` accepts `output_margin`, `pred_leaf`, `pred_contribs` or
`pred_interactions`. Select at most one. For approximate contributions, set
both `pred_contribs=True` and `approx_contribs=True`. Interactions are exact
only. Classifiers return the requested arrays without converting them to
class labels. `strict_shape=True` keeps the output group axis.

After early stopping, estimators use the best iteration for `None` or
`iteration_range=(0, 0)`. With a positive `begin`, `(begin, 0)` selects all
remaining rounds. The native `Model.predict` uses all rounds by default.

For a fitted Vulkan estimator `est` with at least four boosting rounds,
compare contributions with raw margins over the same range. The end of
the range is exclusive.

```python
options = dict(iteration_range=(1, 4), strict_shape=True)
values = est.predict(X, pred_contribs=True, **options)
margins = est.predict(X, output_margin=True, **options)
```

Contributions include the bias as the last entry and sum to the raw margin
within floating-point precision. If you use `base_margin`, pass the same
values to both calls. For `F` features, interactions return
`(F + 1) * (F + 1)` values per row and output group. The model and one
complete row must fit on each selected adapter. Python returns the entire
result as a NumPy array, so split large requests into batches. For
multi-quantile models, explanations follow the raw output order before
the predicted quantiles are sorted. Use `output_margin=True` to compare
the corresponding outputs. See [output shapes](#strict_shape).

#### Rust without Python

The default Rust build supports CPU. Enable the `vulkan` Cargo feature to
use `ferrisboost::vulkan` without Python. The `cuda` feature is independent.
The `python` feature includes Vulkan support.

Call `ferrisboost::vulkan::devices()?` to enumerate local adapters. Use
`device.selector()` for the selected adapter. Enumeration can fail if
Vulkan is unavailable. Each Rust training call owns its device for that fit.

Call `train` with a column-block source, labels, evaluation sets,
a `TrainConfig` and callbacks. Use `train_weighted_with_grow_policy` to
supply weights and a growth policy. Ranking takes one weight per query
group. Leave `TrainConfig::histogram_backend` unset.

Use `predict_selected` for dense, row-major `f32` input in model feature
order. Choose `Output::Scores`, `Output::Margins` or `Output::Explain`
with `ferrisboost::explain::Kind`. Rust Vulkan SHAP accepts trees through
depth 14 with finite, nonnegative node cover. `TreeSelection::All` uses all trees. `First(n)` counts individual
trees, while `Iterations { begin, end }` counts whole boosting rounds in
`[begin, end)`. An end of zero means through the last round.

`predict_files` accepts paths, directories and globs for CSV, CSV.gz and
Parquet. It delivers batches in sorted, deduplicated file order and returns
the total row count. For example, inside a function returning a `Result`
with a fitted `model`:

```rust
use ferrisboost::vulkan::{predict_files, FileOptions, Output, TreeSelection};

let options = FileOptions {
    trees: TreeSelection::Iterations { begin: 1, end: 4 },
    output: Output::Margins,
    batch_rows: 512,
    ..Default::default()
};
let rows = predict_files("vulkan", &model, &["data/*.parquet".into()], options,
    |count, values| {
        println!("{count} rows, {} margin values", values.len());
        Ok(())
    })?;
```

`FileOptions` uses the same tree and output choices as `predict_selected`.
Set `header=false` for positional CSV. Supply starting margins with
`FileMargins::Values` in row order or `FileMargins::Columns` with one
named column per output for a named model. Leaves ignore starting margins.
The callback borrows a flat row-major slice for each batch. A later error
can occur after earlier batches have been delivered.

## Prediction

`Model.predict()` supports both file paths (the recommended path for large test sets) and in-memory NumPy arrays. The return value is a `float32` `numpy.ndarray`. It is one-dimensional, with shape `(n,)`, except for multiclass models, which return two-dimensional `(n, num_class)` probabilities or margins, and models with several `quantile_alpha` values, which return `(n, n_quantiles)` (each row sorted ascending); `multi:softmax` returns a one-dimensional array of class indices unless `output_margin=True` (see [Multiclass prediction](#multiclass-prediction)). Predictions are in the objective's output space: probabilities for `binary:logistic` and `reg:logistic`, class decisions for `binary:hinge`, raw margins for `binary:logitraw`, `exp(margin)` for `count:poisson`, `reg:gamma`, `reg:tweedie`, `survival:cox` and `survival:aft`, and the margin itself for other regression objectives; `output_margin=True` returns the raw margin. Prediction has its own CPU thread control and does not inherit training `nthread`:

```python
prediction = model.predict(data, predict_threads=0)  # process-aware auto
reference = model.predict(data, predict_threads=1)   # explicit serial path
gpu_allowed = model.predict(data, use_gpu=True)      # CUDA build; GPU 0 when worthwhile
```

`predict_threads=0` automatically selects the CPU thread count. A positive
value sets it explicitly.

### Selecting a prediction device

`Model.predict` and `Model.predict_to_parquet` default to CPU scoring,
regardless of the training device or `gpu_math`. With no `device` argument,
`model.predict(data, use_gpu=True)` lets a CUDA build choose between CPU
and CUDA GPU 0 for ordinary scoring. Small batches can stay on the CPU.

Use `device` to select where to score each
batch. Choose the example that matches your installed backend and adapters.

```python
scores = model.predict(data, device="cpu")
scores = model.predict(data, device="cuda")  # CUDA ordinal 0
margins = model.predict(data, device="cuda:0", output_margin=True)
scores = model.predict(data, device="vulkan:0,1")  # Two listed Vulkan adapters
```

An explicit CUDA selector uses one GPU even for small batches. Vulkan
accepts `"vulkan"`, `"vulkan:N"` or a list such as `"vulkan:0,1"`. See
[Vulkan training and GPU prediction](#vulkan-training-and-gpu-prediction)
for adapter discovery. Omit `use_gpu` when specifying `device`. Combining
`use_gpu=True` with `"cpu"` or a Vulkan selector raises `ValueError`.
`predict_to_parquet` accepts `device` but has no `use_gpu` argument.

The first Vulkan prediction includes device setup. Repeated calls using
the same model, tree range and devices can reuse GPU resources. The idle
session may retain device memory between calls. Starting GPU training
through `fb.train` releases that idle session. Concurrent predictions
can require additional memory.

CUDA prediction supports numeric and categorical splits and optional
per-row `base_margin` values. Missing values follow the default direction
stored in each tree. Predictions preserve input order.

### File prediction

File prediction reads input in batches. `predict()` still returns a complete
NumPy array. Use `predict_to_parquet()` to stream output batches to disk.
With Vulkan, scores and raw margins read named `base_margin` columns in
batches alongside the features. Allow room in host memory for the complete
margin columns when using CPU or CUDA, or when requesting explanations
or leaf indices through Python. Starting margins do not affect leaf indices.

```python
# Single file (.parquet, .pq, .csv, or .csv.gz):
prediction = model.predict("test.parquet", predict_threads=0)

# Multi-file or partitioned dataset (list of files, directory path, or glob):
prediction = model.predict(["test_part_0.parquet", "test_part_1.parquet"])
prediction = model.predict("data/test_partitions/")
prediction = model.predict("data/test_*.parquet")

# Only for a positional model trained on features in the same order:
prediction = model.predict("test.csv", header=False)
```

```python
# Stream file prediction directly to one Parquet output:
rows_written = model.predict_to_parquet(
    "data/test_partitions/",
    output_path="predictions.parquet",
    output_margin=False,
    n_trees=None,
    predict_threads=0,
    prediction_column="prediction",
)
```

The model's feature mapping determines how Parquet and CSV columns are matched.
A named model matches by name in any column order and ignores extra columns,
such as labels. Every model feature must be present, even if no tree uses it.
Only columns used by the trees are decoded for scoring. This also applies to
explanations and `predict_to_parquet`.

A positional model requires exactly `model.n_features` columns in training
order for both Parquet and CSV. Pass `header=False` for positional CSV only.

A model without a recorded schema can use files when it has complete, unique
feature names, as in an XGBoost model trained with `feature_names`. Otherwise,
file input raises `ValueError`. See
[An XGBoost model has no feature names](#an-xgboost-model-has-no-feature-names).

File prediction preserves row order within each file and processes files
in sorted order. For automatic CPU sizing, leave `ingest_threads` and
`predict_threads` at zero.

`predict_to_parquet()` accepts a file, list of files, directory or glob.
For arrays, use `predict()`. Scoring defaults to CPU. To select a GPU,
pass a [prediction device](#selecting-a-prediction-device) such as
`device="cuda:0"` or `device="vulkan"`.

Choose a new `.parquet` or `.pq` output path. The method returns the number
of rows written. Output uses Snappy compression and non-null `float32`
columns. A failed call removes its partial output.

| Output | Columns |
|---|---|
| Scalar prediction or `multi:softmax` class index | One column named by `prediction_column` |
| Multiclass probabilities or raw margins | One per class, such as `prediction_0`, `prediction_1` |
| Multiple quantiles | One per quantile in `quantile_alpha` order |

See [Multiclass prediction](#multiclass-prediction). Set `quiet=True` when
training or loading to suppress routine prediction logs. Automatic thread
selection accounts for reading, scoring and writing. Explicit thread
settings can produce an oversubscription warning.

### The `missing` sentinel in prediction

`predict(data, missing=...)` and `predict_to_parquet(..., missing=...)` take the
same `missing` as training (default `NaN`) and apply it to arrays, DataFrames,
tables and files, including `pred_contribs`, `pred_interactions`, `pred_leaf`,
`iteration_range`, and multiclass models. The model file does not record it, so
pass the value you trained with. See
[Missing values](#missing-values-and-the-missing-sentinel).

### In-memory array prediction

Prediction also accepts a two-dimensional NumPy `float32` array with the same number and order of features used for training:

```python
X_test = np.asarray(X_test, dtype=np.float32)

prediction = model.predict(X_test)
raw_margin = model.predict(X_test, output_margin=True)
first_20_trees = model.predict(X_test, n_trees=20)
rounds_10_to_19 = model.predict(X_test, iteration_range=(10, 20))
```

`iteration_range=(begin, end)` selects boosting **rounds** in `[begin, end)`.
A multiclass round contains `num_class` trees. The alternative `n_trees`
counts individual trees. Choose only one option.

For `Model.predict`, an end of zero means through the last round, so
`(0, 0)` uses all rounds. A valid `(k, k)` with positive `k` selects no
trees. With `output_margin=True`, this returns the supplied `base_margin`
or the model's starting margin. Invalid ranges raise `ValueError`.
See [estimator defaults after early stopping](#estimators-and-shap).

NumPy input may be C-contiguous, Fortran-contiguous or strided. Non-`float32` arrays must be converted explicitly with `np.asarray(..., dtype=np.float32)`. pandas `DataFrame`s and PyArrow `Table`s are accepted directly and converted to `float32` (categorical columns become the model's category codes; see [How categorical input is coded](#how-categorical-input-is-coded)). For a model trained on named columns (a DataFrame, a PyArrow table, Parquet, or a CSV with a header), their columns are matched to the model's features by name: order does not matter, extra columns are ignored, and a missing one is an error. This also applies to the explanation options (`pred_contribs`, `pred_interactions`, `pred_leaf`).

The first CUDA prediction can take longer. For repeated predictions,
reuse the same model and device.

The model exposes these properties:

```python
print(model.num_trees)
print(model.n_features)
print(model.best_iteration)
print(model.best_score)
print(model.evals_result())
```

### How categorical input is coded

Prediction (`predict` with every option, `predict_to_parquet`, CPU or GPU),
validation sets (`evals`, `eval_set`) and the scikit-learn estimators'
`predict`, `predict_proba` and `apply` turn a categorical feature's input into
the model's category codes by the same rules. What applies depends on whether
the model stores a category list for the feature (`Model.get_categories()`):

| Input for a categorical feature | Feature with string categories | Feature with integer categories | Feature without a list |
|---|---|---|---|
| NumPy array | codes as given | codes as given | codes as given |
| pandas string `category` column, PyArrow string dictionary | re-coded by value | `ValueError` (type mismatch) | the column's codes (positions in its categories, dictionary indices) |
| Parquet string dictionary or string column | re-coded by value | `ValueError` (type mismatch) | `ValueError` |
| pandas integer `category` column, PyArrow or Parquet integer dictionary | `ValueError` (type mismatch) | re-coded by value | the **values** as codes |
| pandas / PyArrow / Parquet plain integer column | codes as given | looked up **by value** | codes as given |
| pandas / PyArrow / Parquet float column | codes as given | codes as given | codes as given |
| CSV column | read as text and re-coded by value (`1` is the category `"1"`) | integers looked up **by value**; a decimal column is codes as given | integers as codes; text raises `ValueError` |

- **Re-coded / looked up by value**: the value's position in the model's list
  is the code, so input may list its categories in any order or a subset. A
  category not in the list raises `ValueError`, as in XGBoost; a missing value
  (null, `NaN`, `pd.NA`, an empty CSV field) stays missing.
- **Codes**: integers `0..` taken as the category codes the model was trained
  on. A null or `NaN` is missing; a negative value, a value the feature never
  had in training, or a value at or above 2^24 goes left at a categorical
  split, and a fractional value is truncated toward zero. An integer
  `category` column or dictionary on a feature without a list is read by its
  values exactly like the same column in a Parquet file, so category order
  and chunking do not matter.
- A column means the same whether it comes from a file, a pandas DataFrame or
  a PyArrow table: the column's type decides, not its source. Only NumPy
  arrays, which carry no column types, are always codes (as in XGBoost).
- A float column is codes as given even when its values are whole numbers
  (`10.0`), in files and in memory. A pandas integer column with a `NaN` is
  `float64`; use the nullable `Int64` dtype to have it looked up by value.
- The `missing` sentinel applies to the codes (after decoding a dictionary or
  looking up a value).

## Feature importance, SHAP values, and leaf indices

These follow XGBoost 3.4.1 (`Booster.get_score` and the `pred_contribs`, `approx_contribs`, `pred_interactions`, and `pred_leaf` options of `Booster.predict`) and work on models trained by FerrisBoost or loaded from XGBoost JSON.

```python
model.get_score()                           # {"f0": 12.0, "f3": 7.0, ...}
model.get_score(importance_type="gain")

contribs = model.predict(X_test, pred_contribs=True)          # (n, n_features + 1)
saabas = model.predict(X_test, pred_contribs=True, approx_contribs=True)
inter = model.predict(X_test, pred_interactions=True)         # (n, n_features + 1, n_features + 1)
leaves = model.predict(X_test, pred_leaf=True)                # (n, n_trees)
```

`get_score(importance_type=...)` returns `{feature_name: score}` for every feature used in at least one split, in feature order; features that are never used are omitted. `importance_type` is one of:

- `"weight"` (default): the number of splits that use the feature across all trees.
- `"gain"` / `"total_gain"`: the average / summed split gain of those splits.
- `"cover"` / `"total_cover"`: the average / summed Hessian sum (`sum_hessian`) of the split nodes.

Names are the model's feature names (the column names of a pandas DataFrame, PyArrow table, Parquet file, or headered CSV), or `f0`, `f1`, ... when the model was trained from a NumPy array. The scores come from the gain and Hessian sum that every tree node stores, so they also work on models loaded from XGBoost JSON.

`predict(..., pred_contribs=True)` returns exact TreeSHAP values in margin space. Every row sums to the raw margin (`output_margin=True`), and the last column is the bias term: the model's `base_score` (as a margin) plus the cover-weighted mean of the trees. With `approx_contribs=True` it returns the faster Saabas attribution instead. Multiclass models return `(n, num_class, n_features + 1)`, one attribution matrix per class; multi-quantile models return `(n, n_quantiles, n_features + 1)`.

`pred_interactions=True` returns SHAP interaction values `(n, n_features + 1, n_features + 1)` (multiclass: `(n, num_class, n_features + 1, n_features + 1)`). The matrices are symmetric, each row sums to the matching `pred_contribs` row, and the whole matrix sums to the margin. Memory grows with `n * (n_features + 1)^2`, so score wide data in batches. Combining `pred_interactions=True` with `approx_contribs=True` raises an error: XGBoost 3.4.1 returns a diagonal-only matrix there.

`pred_leaf=True` returns, for every row, the node index of the leaf it reaches in each tree, as `float32` like XGBoost; indices are node ids within the tree. The result has shape `(n, n_trees)` (a multiclass model has `num_class` trees per round).

These options accept a two-dimensional `float32` array, a pandas DataFrame, a PyArrow table, or file paths (bound by column name, streamed in batches). `n_trees` limits the trees used, with the same meaning as in normal prediction, and `predict_threads` controls CPU workers; results are identical for every thread count. Only one of `pred_contribs`, `pred_interactions`, and `pred_leaf` can be set per call, and none combines with `output_margin`. A per-row `base_margin` replaces the intercept in the bias column, as in XGBoost (see [Starting margins](#starting-margins-base_margin)); `pred_leaf` ignores it.

#### `strict_shape`

`predict(..., strict_shape=True)` gives the output a shape that does not depend on the model type, exactly as XGBoost's `strict_shape`. The default shapes drop the output-group axis when there is a single group; with `strict_shape=True` it is always present:

| Output | Default | `strict_shape=True` |
|---|---|---|
| Prediction / `output_margin` | `(n,)`, or `(n, groups)` for multiclass probabilities, multiclass margins and multi-quantile models | `(n, groups)`; `groups` is 1 for regression, binary, ranking, single-quantile and `multi:softmax` class indices |
| `pred_contribs` | `(n, F + 1)`, or `(n, groups, F + 1)` | `(n, groups, F + 1)` |
| `pred_interactions` | `(n, F + 1, F + 1)`, or `(n, groups, F + 1, F + 1)` | `(n, groups, F + 1, F + 1)` |
| `pred_leaf` | `(n, n_trees)` | `(n, rounds, groups, 1)` (the last axis is the trees per round and group, always 1 here); `n_trees` must be a whole number of rounds |

It only reshapes the finished array (a view of the same values) and applies to every input type and to `iteration_range`; `rounds` counts the rounds actually used. `predict_to_parquet` has its own column layout and no such option.

#### SHAP on the GPU

For [Vulkan explanations](#estimators-and-shap), pass `device="vulkan"`
or a specific Vulkan selector to `Model.predict`. You can request exact
or approximate contributions, exact interactions or leaf indices.

`device="cuda"` and `device="cuda:0"` select CUDA GPU 0 for explanations
and leaf indices. Other CUDA ordinals raise `NotImplementedError` for
these outputs.

For nonempty inputs in CUDA builds, `use_gpu=True` selects CUDA GPU 0 for
`pred_contribs`, `pred_interactions` and `pred_leaf`. For approximate
contributions, set both `pred_contribs=True` and `approx_contribs=True`.
These calls support categorical models, imported XGBoost models and per-row
`base_margin`. Results match the CPU path bit for bit. If even one row of
interaction values exceeds available GPU memory, use the CPU.

For ordinary scoring without an explanation option, see [Selecting a prediction device](#selecting-a-prediction-device).

## Save, load, and exchange models with XGBoost

A trained `Model` exposes `objective`, `n_features`, `feature_names`,
`num_trees`, `num_class` and `quantile_alpha`. `num_class` counts outputs.
It is 1 for binary classification and equals the number of requested
quantiles for multi-quantile regression. `num_trees` counts individual
trees across all outputs. If no early-stopping result is stored,
`best_iteration` and `best_score` are `None` on the model and raise
`AttributeError` on a scikit-learn estimator. Continuing training without
early stopping preserves previously stored results.

Use JSON to exchange supported `gbtree` models between FerrisBoost and
XGBoost. You can load the same model on a different prediction device.

- Use a supported objective, scalar leaves and `num_parallel_tree=1`.
  Multiclass and multi-quantile models need one tree per output in the
  usual output order for each round. Other multi-target models, vector
  leaves, random forests, `dart` and `gblinear` are unsupported.
- For file prediction and continuation from an imported XGBoost model,
  [supply feature names](#an-xgboost-model-has-no-feature-names).
  For arrays, keep the original feature order.
- Model interchange does not guarantee that training independently with
  the two libraries produces the same trees. Compare the same model and
  iteration range. Transformed scores can differ slightly across backends.

```python
model.save_model("model.json")

restored = fb.Model.load_model("model.json")
prediction = restored.predict(X.astype(np.float32))
```

`model_io_threads=0` selects the thread count automatically, independently
of file input and training. You can set it separately for each operation.

```python
model.save_model("model.json", model_io_threads=2)
restored = fb.Model.load_model("model.json", model_io_threads=2)
```

Pass `quiet=True` to suppress routine model I/O messages.

XGBoost can load a model written by FerrisBoost:

```python
import xgboost as xgb

booster = xgb.Booster(model_file="model.json")
xgb_prediction = booster.predict(xgb.DMatrix(X))
```

FerrisBoost can also load compatible XGBoost JSON models:

```python
xgb_model = xgb.train(
    {
        "objective": "binary:logistic",
        "tree_method": "hist",
        "base_score": 0.5,
    },
    xgb.DMatrix(X, label=y),
    num_boost_round=20,
)
xgb_model.save_model("xgboost-model.json")

ferris_model = fb.Model.load_model("xgboost-model.json")
```

Evaluation history is not stored in model JSON, so a loaded model returns an
empty `evals_result()`.

## Supported parameters

`fb.train` takes a parameter dictionary followed by the training data.
Pass the label, number of rounds, validation sets and other per-fit inputs
directly to the function. The signature below shows the defaults.

```python
fb.train(
    params, data, label=None, num_boost_round=10,
    evals=(), early_stopping_rounds=None, evals_result=None,
    verbose_eval=False, callbacks=None, header=True, quiet=False,
    weight=None, feature_types=None, base_margin=None, base_margin_eval_set=None,
    init_model=None, xgb_model=None, qid=None, group=None,
    eval_qid=None, eval_group=None, label_lower_bound=None, label_upper_bound=None,
)
```

Use the following keys in `params`. For example, put `device` in `params`
for training and pass it directly to `model.predict` for prediction.

| Parameter | Default | Notes |
|---|---:|---|
| `objective` | `binary:logistic` | `reg:logistic`, `binary:logitraw`, `binary:hinge`, `reg:squaredlogerror`, `reg:absoluteerror`, `reg:expectileerror`, `survival:cox`, `survival:aft`, `binary:logistic`, `reg:squarederror`, `count:poisson`, `reg:gamma`, `reg:tweedie`, `reg:pseudohubererror`, `reg:quantileerror`, `multi:softprob`, `multi:softmax`, `rank:ndcg`, `rank:pairwise`, `rank:map` |
| `lambdarank_pair_method`, `lambdarank_num_pair_per_sample`, `lambdarank_normalization`, `lambdarank_score_normalization`, `ndcg_exp_gain` | `"topk"`, unset, `True`, `True`, `True` | Ranking objectives only; see [Learning to rank](#learning-to-rank) |
| `lambdarank_unbiased`, `lambdarank_bias_norm` | `False`, `1.0` | Unbiased LambdaMART with position-bias estimation; see [Learning to rank](#learning-to-rank) |
| `expectile_alpha` | `None` | Required scalar for `reg:expectileerror`, in `[0, 1]`. Arrays are unsupported |
| `quantile_alpha` | `None` | Required for `reg:quantileerror`: a quantile in `[0, 1]`, or an ascending list of up to 64 quantiles for one multi-output model (one tree per quantile per round; `predict` returns `(n, n_quantiles)`). Unsorted or out-of-range values raise `ValueError` |
| `num_class` | `None` | Number of classes, at least 2. Required for `multi:softprob` and `multi:softmax`, ignored otherwise. Labels are integers in `[0, num_class)` |
| `tweedie_variance_power` | `1.5` | Variance power of `reg:tweedie`, in `[1, 2)` |
| `huber_slope` | `1.0` | Slope of `reg:pseudohubererror` and its `mphe` metric; must be non-zero |
| `aft_loss_distribution` | `"normal"` | AFT noise distribution: `"normal"`, `"logistic"`, or `"extreme"` |
| `aft_loss_distribution_scale` | `1.0` | Positive finite AFT distribution scale |
| `custom_objective` | `None` | An `fb.CustomObjective` descriptor for scalar regression, multiclass, or ranking. See [Custom objectives](#custom-objectives) |
| `max_depth` | `6` | Maximum tree depth (`0..=14`). Zero makes each tree root-only. |
| `max_bin` | `255` | Must be between 1 and 65535. Features with more than 255 bins use 2 bytes per value instead of 1 (CPU and GPU) |
| `eta` | `0.3` | Alias: `learning_rate` |
| `lambda` | `1.0` | Alias: `reg_lambda` |
| `gamma` | `0.0` | Minimum split loss |
| `min_child_weight` | `1.0` | Minimum child Hessian |
| `alpha` | `0.0` | L1 regularization on leaf weights; alias: `reg_alpha` |
| `max_delta_step` | `0.7` for Poisson, otherwise `0.0` | Maximum absolute leaf weight before `eta`. Setting `0` disables the limit, including for Poisson |
| `scale_pos_weight` | `1.0` | Scales gradients and Hessians for rows with label `1` for six built-in objectives. See [Regularization and class imbalance](#regularization-and-class-imbalance) for the objective list and effect on `base_score`. Custom objectives require `1` |
| `subsample` | `1.0` | Deterministic per-tree row sampling in `(0, 1]`; rows that were not sampled do not shape the tree, but still receive its leaf values |
| `sampling_method` | `"uniform"` | `"uniform"` or `"gradient_based"`; the latter uses current gradient/Hessian scores for row sampling; see [Gradient-based row sampling](#gradient-based-row-sampling) |
| `colsample_bytree` | `1.0` | Deterministic per-tree feature sampling in `(0, 1]` |
| `colsample_bylevel` | `1.0` | Per-level feature sampling in `(0, 1]` from the per-tree set; see [Feature sampling](#feature-sampling) |
| `colsample_bynode` | `1.0` | Per-node feature sampling in `(0, 1]` from the per-level set; see [Feature sampling](#feature-sampling) |
| `feature_weights` | `None` | nonnegative feature sampling weights as a positional vector or named dictionary; see [Feature weights](#feature-weights) |
| `cols_per_block` | automatic | Positive integer. Leave unset to choose the block size automatically for the data and device |
| `nthread` | `0` | Alias `n_jobs`. Zero uses the available physical cores. In `fb.train` use a non-negative value. Only the scikit-learn estimators translate negative `n_jobs` to zero |
| `device` | `"cpu"` | Use `"cpu"` for CPU training. Select one CUDA GPU with `"cuda"` (ordinal 0) or `"cuda:N"`. `fb.train` also accepts `"gpu"` for ordinal 0. Vulkan accepts `"vulkan"`, `"vulkan:N"` or a list of distinct local indices such as `"vulkan:0,1"`. See [Train on GPU](#train-on-gpu) |
| `gpu_memory_budget` | automatic | Positive bytes per selected GPU for training. CUDA reserves headroom and rejects layout overrides that exceed an explicit budget. Vulkan limits live training buffers per adapter and can stream blocks when the cache cannot fit. Driver memory can raise total usage above the budget |
| `gpu_math` | `"exact"` | Vulkan supports only `"exact"`. CUDA supports `"exact"` (CPU parity) and deterministic `"fast"` for [supported objectives](#cuda-training) |
| `device_quantize` | `True` on CUDA, automatic on Vulkan | Selects where to quantize gradients and Hessians. CUDA Fast requires `True`. On Vulkan, omit it for automatic selection, use `False` for the host or `True` to require [device quantization](#training-and-sampling) on one or more compatible local adapters at depths 0 through 14. Every selected adapter needs FP64 and sufficient resources for `True`. CPU training rejects `True` |
| `hist_streams` | automatic | CUDA only. Set `1` or `2` to override automatic selection |
| `resident_blocks` | automatic | CUDA column blocks kept resident, limited to the physical block count. `0` means pure streaming. Larger values reduce repeated uploads and must fit an explicit `gpu_memory_budget` |
| `hist_nodes_per_batch` | automatic | CUDA batch limit from 1 to 32. Set 1 to disable batching. See [CUDA training](#cuda-training) |
| `ingest_threads` | `0` (auto) | Process-visible CPUs, independent work, and memory bound file ingest; independent of `nthread` |
| `model_io_threads` | `0` (auto) | Work/memory-bound ordered tree conversion and model-file I/O; JSON parse/dump remains serial |
| `grow_policy` | `depthwise` | `depthwise` grows in node order by level, `lossguide` splits the highest-gain eligible leaf, and `symmetric` uses one shared split per level. See [Tree growth and feature interactions](#tree-growth-and-feature-interactions) |
| `max_leaves` | `0` | Total leaves per tree. Zero adds no cap and one makes each tree root-only. `symmetric` adds only whole levels |
| `interaction_constraints` | `None` | allowed feature groups by index or name |
| `seed` | `0` | Alias: `random_state` |
| `base_score` | Objective default | Starting prediction in the objective's output space. An explicit scalar applies to every output. See [Starting prediction](#starting-prediction-base_score) for defaults and units |
| `cache_budget_bytes` | automatic | Quantized Parquet feature-block cache budget; supports lists, directories, and globs; zero forces spill. Does not bound total RSS or GPU memory (see [Control the Parquet quantized cache](#control-the-parquet-quantized-cache)) |
| `cache_path` | `None` | Persistent quantized training cache directory for single or multi-file Parquet; validation reuses cuts without using this directory (see [Control the Parquet quantized cache](#control-the-parquet-quantized-cache)) |
| `eval_metric` | objective default | A built-in metric name, an [`fb.CustomMetric`](#custom-evaluation-metrics) descriptor, or a list of both. Early stopping watches the last metric on the last validation set |
| `monotone_constraints` | `None` | `1` / `-1` / `0` per feature: tuple, list, `"(1,-1,0)"` string, or `{feature_name: dir}` dict |
| `missing` | `NaN` | Feature value treated exactly like `NaN` (XGBoost's `DMatrix` `missing`), in training, validation, and prediction. Finite `float32` or `NaN`; `inf` and `float32` max are rejected. Not stored in the model: pass the same `missing` to `predict`. See [Missing values](#missing-values-and-the-missing-sentinel) |
| `enable_categorical` | `False` | Detect pandas `category` and PyArrow dictionary columns as categorical features; see [Categorical features](#categorical-features) |
| `max_cat_to_onehot` | `4` | Categorical features with fewer categories than this use one-vs-rest splits, the others sorted-partition splits (`>= 1`). Large values over thousands of categories are slow |
| `max_cat_threshold` | `64` | Most categories a partition split scans per direction (`>= 1`) |

Use one spelling for each parameter. If you supply both an alias and its
canonical name, the last entry wins. For example, `{"eta": 0.1, "learning_rate": 0.2}`
sets `eta` to `0.2`. The values of `eta`, `lambda`, `gamma`, `min_child_weight`,
`alpha`, `max_delta_step` and `scale_pos_weight` must be finite and non-negative.

Unknown parameters raise `ValueError`. The following XGBoost parameters
also raise `ValueError` when supplied.

- `tree_method` (FerrisBoost currently has only histogram training)
- `num_parallel_tree`

**Per-fit arguments to `fb.train`**

- `num_boost_round` counts boosting rounds (default `10`, minimum `1`). Multiclass and multi-quantile models build one tree per output per round.
- `label_lower_bound` and `label_upper_bound` supply the bounds for `survival:aft`. Use two arrays or two distinct file columns. You can also pass `label=(lower, upper)`. See [Survival objectives](#survival-objectives).
- `evals`, `evals_result`, `verbose_eval` and `callbacks` control [validation](#validation-and-early-stopping) and [monitoring](#custom-callbacks).
- `early_stopping_rounds` sets the number of rounds to wait for improvement. Use `None` to disable early stopping. With a monitored metric, `0` stops after the first round.
- `quiet`: Set `True` to suppress routine progress logging on stderr.
- `header`: Set `False` for headerless CSV files using positional column indices.
- `weight` supplies one weight per row, or one per query for ranking. For files, select a column by name or by index for headerless CSV. Repeat each query weight on every row in that query.
- `feature_types`: `"c"` / `"q"` per feature; see [Categorical features](#categorical-features).
- `base_margin` supplies starting margins. For arrays, `base_margin_eval_set` supplies one entry per validation set. File validation reuses the training margin columns. See [Starting margins](#starting-margins-base_margin).
- `init_model` (alias `xgb_model`): a model, a model JSON path or an `xgboost.Booster` to continue; see [Continue training](#continue-training-init_model).
- For ranking with arrays, pass either `qid` or `group` and use `eval_qid` or `eval_group` for validation. Files take a `qid` column that validation files reuse. See [Learning to rank](#learning-to-rank).

Keyword options of `Model.predict(data, output_margin=False, n_trees=None, header=True, *, predict_threads=0, use_gpu=False, iteration_range=None, pred_contribs=False, approx_contribs=False, pred_interactions=False, pred_leaf=False, missing=nan, base_margin=None, strict_shape=False, device=None)` are described under [Prediction](#prediction) (categorical input: [How categorical input is coded](#how-categorical-input-is-coded)), [Feature importance, SHAP values, and leaf indices](#feature-importance-shap-values-and-leaf-indices), and [The `missing` sentinel in prediction](#the-missing-sentinel-in-prediction). `Model.predict_to_parquet` takes `output_margin`, `n_trees`, `header`, `predict_threads`, `prediction_column`, `iteration_range`, `missing`, `base_margin` (a column name or a list of
column names for multi-output models) and `device`. See [Selecting a prediction device](#selecting-a-prediction-device) for both methods.

`Model.save_model(path, quiet=None, model_io_threads=None)` and `Model.load_model(path, quiet=False, model_io_threads=0, ingest_threads=0)` take the thread and logging options described under [Save, load, and exchange models with XGBoost](#save-load-and-exchange-models-with-xgboost).

## Common errors

### The label argument has the wrong type

- For NumPy, pandas or PyArrow input, pass an array-like label vector.
- For Parquet or CSV with headers, pass a column name.
- For headerless CSV, use `header=False` and a zero-based integer column index.
- For AFT, supply [both label bounds](#survival-objectives) in place of `label`.

### Prediction rejects the input dtype

Convert prediction input explicitly:

```python
X_test = np.asarray(X_test, dtype=np.float32)
prediction = model.predict(X_test)
```

### Prediction reports the wrong number of features

The prediction matrix must have exactly `model.n_features` columns in training
feature order. File label columns are excluded automatically during training;
do not include the label as a prediction feature.

### Labels do not fit the objective

Training validates labels before the first round: `binary:logistic`, `binary:logitraw`,
and `binary:hinge` need labels in `[0, 1]`; `reg:squaredlogerror` needs finite
labels greater than `-1`; `count:poisson` and `reg:tweedie` need non-negative labels,
`reg:gamma` needs strictly positive labels, and multiclass objectives need
integer labels in `[0, num_class)`. `rank:ndcg` with `ndcg_exp_gain=True` needs
integer relevance in `[0, 31]`, and `rank:map` (and the `map` / `pre` metrics)
need binary 0 / 1 labels.

### Which exception type is raised

Rejected input raises `ValueError`: invalid parameters, labels that do not fit the
objective (including ranking relevance labels), invalid weights or `base_margin`,
a `base_score`, `feature_types` or objective that conflicts with the model being
continued, missing or surplus columns in a file, unsupported column types or
reserved values in a file, and a persistent cache that does not match the call.
Invalid device selectors raise `ValueError`. Device initialization can raise
`ValueError` or `RuntimeError`. Unsupported prediction modes can raise
`NotImplementedError`. I/O or internal failures can raise `RuntimeError`.

A missing model file raises `FileNotFoundError`. A data path that matches
no files raises `ValueError`. Callback exceptions retain their original
type. An incorrect Python argument type can raise `TypeError`.

### An XGBoost model has no feature names

An XGBoost model JSON trained on an array has no feature names and records no
FerrisBoost schema mode, so `predict`, `predict_to_parquet`, explanations and
`fb.train(..., init_model=)` on **files** raise `ValueError`. Use an array (you own
the column order), or give the model names so that columns are bound by name:

```python
booster = xgboost.Booster()
booster.load_model("model.json")
booster.feature_names = ["age", "income", "tenure"]   # the training column order
booster.save_model("model_named.json")
```

### Ranking needs query groups

`rank:ndcg`, `rank:pairwise` and `rank:map` raise `ValueError` (asking for
`qid=` / `group=`) when neither `qid` nor `group` is given (a `qid` column name for file input), when `qid` is
not sorted along the rows, when group sizes do not add up to the row count, or
when the weights are not one per query group. For in-memory validation,
supply `eval_qid` or `eval_group`. For files, pass the training `qid` column
name (zero-based index for headerless CSV). Validation reuses that column.
File inputs reject `group`, `eval_qid` and `eval_group`.
See [Learning to rank](#learning-to-rank).

### A multiclass objective is missing `num_class`

`multi:softprob` and `multi:softmax` need `num_class >= 2` in the parameters.
`num_class` must also be larger than the largest label.

### A metric does not fit the objective

Use `logloss`, `error`, `error@t`, `auc` and `aucpr` with `binary:logistic`,
`reg:logistic` or `binary:logitraw`. Hinge classification also accepts
`error` and `error@t`. Ranking also accepts `auc` and `aucpr`.
`mlogloss` and `merror` require a multiclass objective, and
multiclass objectives accept only those two. `quantile` requires
`reg:quantileerror`. `tweedie-nloglik` must be written with its variance power,
such as `tweedie-nloglik@1.5`.

### All labels are zero with a log-link objective

For `count:poisson` or `reg:tweedie` with all-zero labels, supply a positive
starting value such as `"base_score": 0.1`. For `reg:gamma`, every label
must be strictly positive regardless of `base_score`.

### A feature equals the largest float32 value

Feature values exactly equal to `numpy.finfo(numpy.float32).max` are rejected
in training, validation and prediction, and the error names the feature
column (or, for NumPy input, the row and column). That value is reserved for
split boundaries. Rescale or clip the feature, for example to
`numpy.nextafter(numpy.float32(numpy.finfo(numpy.float32).max), 0)`, which is
accepted. File prediction only reads the columns the model uses, so a value in
a column the model never reads is not checked and cannot affect the result.

### `missing` is rejected

`missing` must be `NaN` or a finite `float32` value. `inf`, `-inf`,
`numpy.finfo(numpy.float32).max`, and numbers that overflow `float32` raise
`ValueError` naming `missing`, in `fb.train`, `Model.predict`,
`predict_to_parquet`, and the scikit-learn constructors (at `fit`). Use a
different sentinel such as `-999`. Setting a sentinel does not relax the other
feature rules: a feature that is itself `+/-inf` or `float32` max is still an
error.

### `reg:quantileerror` needs a valid `quantile_alpha`

`reg:quantileerror` raises `ValueError` without `quantile_alpha`, with a value
outside `[0, 1]`, with a list that is not in ascending order (XGBoost has the
same rule), or with more than 64 values. Pass one quantile, for example `0.9`,
or a sorted list such as `[0.1, 0.5, 0.9]`.

### A categorical column is rejected

- `categorical feature ... contains the value ...`: categorical columns must
  hold integer codes in `0..=65533`, with `NaN` or null for a missing value.
  Negative, fractional, or larger codes are rejected; re-encode the categories
  compactly. A feature can have at most 65,534 categories.
- `... is a category dtype` / `... is a dictionary type`: set
  `params["enable_categorical"] = True` for pandas categorical columns and
  PyArrow dictionary columns. Declaring `feature_types` alone is insufficient.
- `feature_types` must have one `"c"` or `"q"` per feature; for files it counts
  feature columns only (not the label or weight column).
- `... was inferred as Utf8; only numeric columns are supported ...` (CSV):
  declare the text column `"c"` in `feature_types` to train it as named
  categories, or fix stray characters in a numeric column.
- `... holds the category ..., which is not in the model's categories` /
  `... not in the training categories`: a validation or prediction row holds a
  category the training data did not have. XGBoost rejects it too; map such
  values to a known category or to missing before scoring.
- `... the category data type must match the training data`: the model's
  categories are strings and the input's are integers, or the reverse.

### An explanation option is rejected

`pred_contribs`, `pred_interactions`, and `pred_leaf` allow only one per call and
cannot be combined with `output_margin`. `pred_interactions=True` together with
`approx_contribs=True` is rejected because XGBoost 3.4.1 returns only a diagonal
matrix there.

### `iteration_range` is rejected

`iteration_range=(begin, end)` counts boosting rounds. It raises `ValueError`
when `end` is beyond the model's rounds, when `begin > end`, or when `n_trees`
is also given.

### Cache options are rejected for CSV or in-memory input

`cache_path` and `cache_budget_bytes` support Parquet file inputs, including
lists of files, directories, and globs. They remain unsupported for CSV and
in-memory NumPy, pandas, and PyArrow data. Use Parquet for these cache options,
or omit them for those input types.

### A persistent cache is rejected with a `missing` message

The cache was quantized with a different `missing` than the current call.
Bins built for one sentinel are wrong for another, so use a new `cache_path` or
remove the old cache.

### Training stops with a non-finite gradient error

Some valid but extreme inputs make a gradient or Hessian overflow to `inf` or
`NaN` during training, for example `reg:gamma` with a tiny explicit
`base_score`, very large sample weights, or huge labels with a log-link
objective. Training then stops with an error mentioning a non-finite gradient
or Hessian instead of producing a corrupt model. Reduce the extreme labels,
weights, `base_score`, or objective parameters; the estimated default
`base_score` avoids the most common case.

### Early stopping does not stop

Early stopping requires at least one validation set. Without `evals`, there is
no metric for the early-stopping callback to watch.

### A persistent cache is rejected

Do not reuse a cache directory after changing data identity, feature schema,
label column, `max_bin`, or another cache-defining setting. Use a new directory
or remove the obsolete cache deliberately.

### CUDA is requested on a build without CUDA support

Without CUDA support, requesting CUDA training raises `ValueError` and
requesting CUDA prediction raises `NotImplementedError`. Use `device="cpu"`
for training and omit `device` and `use_gpu` for CPU prediction. For CUDA,
install a CUDA-enabled wheel or rebuild from source.

```bash
uv run --no-sync maturin develop --release --features "cuda,python,pyo3/extension-module"
```

### A prediction device or Vulkan adapter is unavailable

Run `fb.list_gpus()` to check which selectors this process can see.
For Vulkan adapter details, use `fb.vulkan_devices()`.

If `predict` or `predict_to_parquet` rejects the `device` keyword, check the
[installed version](#install). For Vulkan, check the system loader and GPU
driver, then call `fb.vulkan_devices()`. Select each listed index at most
once. CUDA accepts only one ordinal per call.
See [Selecting a prediction device](#selecting-a-prediction-device).

### Header and label specification mismatch

- When `header=True` (default), `label` must be a column name string (e.g. `label="target"`).
- When `header=False`, `label` must be a 0-based integer column index (e.g. `label=4`).
- `header=False` is only supported for CSV inputs; Parquet schemas always supply column names.

### Positional CSV prediction column count mismatch

For a positional model, supply exactly `model.n_features` columns in
training order. Remove the label column from both CSV and Parquet inputs.
Use `header=False` for positional CSV. See [File prediction](#file-prediction)
for named models and imported models.

### max_depth is out of range

`max_depth` must be an integer between 0 and 14 (`0 <= max_depth <= 14`). Depth 0 produces a root-only tree.

[^wsl]: In WSL, Vulkan availability depends on the driver exposed to Linux.
    Some configurations can experience delays when GPU resources are released.
    Check device discovery in that environment before training.
