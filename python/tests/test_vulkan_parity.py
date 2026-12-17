"""Estimator and native prediction contracts for the development bindings."""

import pickle
from types import SimpleNamespace

import numpy as np
import pytest

import ferrisboost as fb


X = np.random.default_rng(131).standard_normal((96, 4), dtype=np.float32)
X[::11, 1] = -99
Y = (X[:, 0] > X[:, 2]).astype(np.float32)
ESTIMATORS = ("FerrisBoostRegressor", "FerrisBoostClassifier", "FerrisBoostRanker")


@pytest.fixture(scope="module")
def sk():
    pytest.importorskip("sklearn")
    import ferrisboost.sklearn as estimators

    return estimators


def fit(est, y=Y):
    kw = {"qid": np.arange(len(y)) // 8} if hasattr(est, "_score_metric") else {}
    return est.fit(X, y, **kw)


@pytest.mark.parametrize("name", ESTIMATORS)
def test_training_controls(sk, name, monkeypatch):
    from sklearn.base import clone

    cls = getattr(sk, name)
    budget = np.int64(128 << 20)
    est = cls(device="vulkan:2", gpu_memory_budget=budget, cols_per_block=4,
              device_quantize=np.bool_(True), gpu_math="exact")
    copied = pickle.loads(pickle.dumps(clone(est)))
    assert copied.get_params()["gpu_memory_budget"] == budget
    calls = []

    def decline(params, *args, **kwargs):
        calls.append(params)
        raise RuntimeError("device rejected the budget")

    monkeypatch.setattr(sk, "train", decline)
    with pytest.raises(RuntimeError, match="device rejected"):
        fit(copied)
    params, = calls
    assert params["gpu_memory_budget"] == int(budget)
    assert type(params["gpu_memory_budget"]) is int
    assert params["device"] == "vulkan:2" and params["cols_per_block"] == 4
    assert params["device_quantize"] is True
    assert "gpu_memory_budget" not in copied.set_params(gpu_memory_budget=None).get_ferrisboost_params()
    state = est.__getstate__()
    del state["gpu_memory_budget"]
    old = cls.__new__(cls)
    old.__setstate__(state)
    assert clone(old).gpu_memory_budget is None


@pytest.mark.parametrize("key,value", [
    ("device_quantize", "False"), ("device_quantize", 1),
    ("gpu_memory_budget", True), ("gpu_memory_budget", 0), ("gpu_memory_budget", 1.5),
])
def test_invalid_training_controls(key, value):
    with pytest.raises(ValueError, match=key):
        fb.train({key: value}, X, label=Y, num_boost_round=1)


def test_cpu_cannot_require_device_quantization():
    with pytest.raises(ValueError, match="device_quantize=True"):
        fb.train({"device": "cpu", "device_quantize": True}, X, label=Y, num_boost_round=1)


@pytest.fixture(scope="module")
def classifier(sk):
    return fit(sk.FerrisBoostClassifier(n_estimators=4, max_depth=2, n_jobs=1,
                                        missing=-99), np.where(Y, "high", "low"))


@pytest.mark.parametrize("device,selector", [
    ("gpu", "cuda"), ("cuda:1", "cuda:1"), ("vulkan:2,0", "vulkan:2,0"),
])
def test_selector_and_best_range(classifier, device, selector):
    est = pickle.loads(pickle.dumps(classifier)).set_params(device=device)
    calls = []

    def capture(x, **kwargs):
        calls.append(kwargs)
        return np.zeros(len(x), dtype=np.float32)

    est._Booster = SimpleNamespace(best_iteration=1, predict=capture, get_categories=lambda: None)
    est.predict(X)
    est.predict_proba(X, iteration_range=(0, 0))
    est.apply(X, iteration_range=(np.int64(1), 0))
    margin = np.arange(len(X), dtype=np.float32)
    est.predict(X, iteration_range=(1, 3), pred_contribs=True, approx_contribs=True,
                strict_shape=True, base_margin=margin)
    assert est.device == device
    assert [kw["iteration_range"] for kw in calls] == [(0, 2), (0, 2), (1, 0), (1, 3)]
    assert all(kw["device"] == selector and kw["missing"] == -99 for kw in calls)
    assert all(kw["predict_threads"] == 1 for kw in calls)
    assert calls[2]["pred_leaf"]
    assert calls[3]["base_margin"] is margin
    assert all(calls[3][key] for key in ("pred_contribs", "approx_contribs", "strict_shape"))


@pytest.mark.parametrize("span", [(1,), (1, 2, 3), (0.5, 2), (-1, 0), (True, 0), (3, 2), "12"])
def test_invalid_range(classifier, span):
    for method in (classifier.predict, classifier.predict_proba, classifier.apply):
        with pytest.raises(ValueError, match="iteration_range"):
            method(X, iteration_range=span)


@pytest.mark.parametrize("flags", [
    dict(pred_leaf=True, output_margin=True),
    dict(pred_leaf=True, pred_contribs=True),
    dict(pred_interactions=True, pred_contribs=True),
    dict(approx_contribs=True, pred_interactions=True),
    dict(approx_contribs=True),
    dict(pred_contribs="False"),
    dict(strict_shape=1),
])
def test_invalid_estimator_flags(classifier, flags):
    with pytest.raises(ValueError, match="pred_|approx_contribs|strict_shape"):
        classifier.predict(X, **flags)


@pytest.mark.parametrize("name", ESTIMATORS)
def test_sliced_estimator_explanations(sk, name):
    est = fit(getattr(sk, name)(n_estimators=4, max_depth=2, n_jobs=1, missing=-99))
    native = est.get_booster()
    x = X[:17]
    options = dict(iteration_range=(1, 0), strict_shape=True,
                   base_margin=np.linspace(-0.1, 0.1, len(x), dtype=np.float32))
    for flags in (dict(output_margin=True), dict(pred_contribs=True),
                  dict(pred_contribs=True, approx_contribs=True),
                  dict(pred_interactions=True), dict(pred_leaf=True)):
        actual = est.predict(x, **flags, **options)
        expected = native.predict(x, missing=-99, **flags, **options)
        np.testing.assert_array_equal(actual, expected)
    assert est.apply(x, iteration_range=(1, 0)).shape == (len(x), 3)


@pytest.mark.parametrize("objective", ["binary:logistic", "multi:softprob", "multi:softmax"])
def test_strict_class_labels_and_shap(sk, objective):
    classes = 2 if objective == "binary:logistic" else 3
    y = np.array(["a", "b", "c"])[np.arange(len(X)) % classes]
    est = fit(sk.FerrisBoostClassifier(n_estimators=3, n_jobs=1, max_depth=2,
                                       objective=objective), y)
    np.testing.assert_array_equal(est.predict(X, strict_shape=True), est.predict(X)[:, None])
    kw = dict(pred_contribs=True, strict_shape=True, iteration_range=(1, 3))
    np.testing.assert_array_equal(est.predict(X, **kw), est.get_booster().predict(X, **kw))


def test_explicit_cuda_leaf_ordinal_is_not_dropped(classifier):
    est = pickle.loads(pickle.dumps(classifier)).set_params(device="cuda:1")
    with pytest.raises(NotImplementedError, match="ordinal 0"):
        est.apply(X)


def test_vulkan_estimator_explanations(classifier):
    try:
        devices = fb.vulkan_devices()
    except RuntimeError as error:
        if str(error).startswith(("load Vulkan loader", "create Vulkan instance",
                                  "Vulkan 1.1 or newer is required")):
            pytest.skip("Vulkan loader unavailable")
        raise
    indices = [d["index"] for d in devices if d["type"] in (1, 2)]
    if not indices:
        pytest.skip("No integrated or discrete Vulkan GPU")
    est = pickle.loads(pickle.dumps(classifier)).set_params(device=f"vulkan:{indices[0]}")
    options = dict(iteration_range=(1, 3), strict_shape=True,
                   base_margin=np.linspace(-0.5, 0.5, len(X), dtype=np.float32))
    for flags in (dict(pred_contribs=True), dict(pred_contribs=True, approx_contribs=True),
                  dict(pred_interactions=True)):
        actual = est.predict(X, **options, **flags)
        expected = classifier.predict(X, **options, **flags)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
    np.testing.assert_array_equal(est.apply(X, (1, 3)), classifier.apply(X, (1, 3)))
    absent = max(d["index"] for d in devices) + 1
    est.set_params(device=f"vulkan:{absent}")
    with pytest.raises((ValueError, RuntimeError), match=str(absent)):
        est.predict(X, **options, pred_contribs=True)
