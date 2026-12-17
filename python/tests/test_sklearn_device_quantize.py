"""Estimator quantization controls, with no GPU dependency."""
import pickle

import numpy as np
import pytest

pytest.importorskip("sklearn")
from sklearn.base import clone  # noqa: E402

import ferrisboost.sklearn as estimators  # noqa: E402


ESTIMATORS = (
    estimators.FerrisBoostClassifier,
    estimators.FerrisBoostRegressor,
    estimators.FerrisBoostRanker,
)
X = np.arange(96, dtype=np.float32).reshape(48, 2)
Y = (np.arange(len(X)) % 2).astype(np.float32)


def _fit(estimator):
    kwargs = {}
    if isinstance(estimator, estimators.FerrisBoostRanker):
        kwargs["qid"] = np.arange(len(X)) // 4
    return estimator.fit(X, Y, **kwargs)


@pytest.mark.parametrize("cls", ESTIMATORS)
@pytest.mark.parametrize("setting", [None, False, True])
def test_device_quantize_clone_and_reset(cls, setting):
    original = cls(device="vulkan", device_quantize=setting)
    copied = clone(original)
    assert copied.get_params()["device_quantize"] is setting
    restored = pickle.loads(pickle.dumps(copied))
    assert restored.device_quantize is setting
    assert restored.set_params(device_quantize=None) is restored
    assert "device_quantize" not in restored.get_ferrisboost_params()
    assert original.device_quantize is setting


@pytest.mark.parametrize("cls", ESTIMATORS)
@pytest.mark.parametrize("device", ["vulkan", "cuda:0"])
@pytest.mark.parametrize("setting", [None, True, False, np.bool_(False)])
def test_fit_forwards_quantization_and_propagates_backend_errors(monkeypatch, cls, device, setting):
    # Stop at the public training boundary. A declined request must never be
    # retried with the option removed or with another device.
    calls = []

    def decline(params, *args, **kwargs):
        calls.append(params.copy())
        raise RuntimeError("device quantization declined")

    monkeypatch.setattr(estimators, "train", decline)
    estimator = cls(device=device, gpu_math="exact").set_params(device_quantize=setting)
    with pytest.raises(RuntimeError, match="device quantization declined"):
        _fit(estimator)
    params, = calls
    assert params["device"] == device and params["gpu_math"] == "exact"
    if setting is None:
        assert "device_quantize" not in params
    else:
        assert params["device_quantize"] is bool(setting)
    assert estimator.device_quantize is setting


@pytest.mark.parametrize("setting", ["False", "auto", 0, 1, 0.5, [True]])
def test_device_quantize_rejects_non_booleans(setting):
    with pytest.raises(ValueError, match="device_quantize"):
        _fit(estimators.FerrisBoostRegressor(device_quantize=setting))


@pytest.mark.parametrize("device", [None, "cpu", "cuda"])
def test_device_quantize_rejects_incompatible_requests_before_training(monkeypatch, device):
    monkeypatch.setattr(estimators, "train", lambda *a, **kw: pytest.fail("unexpected training"))
    cpu = device in (None, "cpu")
    estimator = estimators.FerrisBoostRegressor(
        device=device, gpu_math="exact" if cpu else "fast", device_quantize=cpu,
    )
    with pytest.raises(ValueError, match="device_quantize"):
        _fit(estimator)


def test_explicit_quantization_does_not_enable_vulkan_fast():
    est = estimators.FerrisBoostRegressor(
        device="vulkan:0", gpu_math="fast", device_quantize=True, n_estimators=1,
    )
    with pytest.raises(ValueError) as exc:
        _fit(est)
    assert str(exc.value) == "Vulkan supports only gpu_math='exact'. Use CUDA for gpu_math='fast'"


@pytest.mark.parametrize("cls", ESTIMATORS)
def test_device_quantize_fitted_restore_and_legacy_state(cls, tmp_path):
    estimator = _fit(cls(device="cpu", device_quantize=False, n_estimators=2, n_jobs=1))
    expected = estimator.predict(X)
    restored = pickle.loads(pickle.dumps(estimator))
    assert restored.get_ferrisboost_params()["device_quantize"] is False
    np.testing.assert_array_equal(restored.predict(X), expected)

    state = estimator.__getstate__()
    del state["device_quantize"]
    legacy = cls.__new__(cls)
    legacy.__setstate__(state)
    assert clone(legacy).get_params()["device_quantize"] is None
    assert "device_quantize" not in legacy.get_ferrisboost_params()
    np.testing.assert_array_equal(legacy.predict(X), expected)

    # Booster JSON carries no estimator training options.
    path = tmp_path / "model.json"
    estimator.save_model(path)
    assert cls.from_file(path).device_quantize is None
    configured = cls.from_file(path, device="vulkan", device_quantize=True)
    assert configured.get_ferrisboost_params()["device_quantize"] is True
