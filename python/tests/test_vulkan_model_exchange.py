"""Exchange the same JSON trees between CPU XGBoost and Vulkan Exact."""

import os
import re

import numpy as np
import pytest

import ferrisboost as fb

xgb = pytest.importorskip("xgboost")


@pytest.fixture(scope="module")
def adapter():
    selected = os.environ.get("FB_TEST_VULKAN_DEVICE")
    if selected is not None:
        assert re.fullmatch(r"vulkan:\d+", selected), selected
        return selected
    try:
        devices = fb.vulkan_devices()
    except RuntimeError as error:
        if str(error).startswith(
            ("load Vulkan loader", "create Vulkan instance", "Vulkan 1.1 or newer is required")
        ):
            pytest.skip("Vulkan loader unavailable")
        raise
    if not devices:
        pytest.skip("No Vulkan compute adapter")
    device = next((d for d in devices if d["type"] in (1, 2)), devices[0])
    return f"vulkan:{device['index']}"


@pytest.mark.parametrize("objective", ["binary:logistic", "multi:softprob"])
def test_vulkan_xgboost_json_exchange(adapter, tmp_path, objective):
    rng = np.random.default_rng(146)
    x = rng.integers(-8, 9, size=(1025, 6)).astype(np.float32)
    x[rng.random(x.shape) < 0.12] = np.nan
    signal = np.nan_to_num(x[:, 0], nan=10.0) + 0.5 * np.nan_to_num(x[:, 1])
    multiclass = objective == "multi:softprob"
    y = np.digitize(signal, [-3, 4] if multiclass else [0]).astype(np.float32)
    # Include held-out rows and an all-missing probe for default split directions.
    train, probe = x[:896], x[896:]
    probe[0] = np.nan
    labels = y[:len(train)]
    dtrain = xgb.DMatrix(train, label=labels, nthread=1)
    dprobe = xgb.DMatrix(probe, nthread=1)
    params = dict(objective=objective, max_depth=3, max_bin=31, eta=0.25,
                  base_score=0.5, nthread=1, seed=146)
    if multiclass:
        params["num_class"] = 3
    vk = dict(params, device=adapter, gpu_math="exact", cols_per_block=2)

    def check(model, booster):
        raw = booster.predict(dprobe, output_margin=True)
        np.testing.assert_array_equal(model.predict(probe, device=adapter, output_margin=True), raw)
        np.testing.assert_array_equal(model.predict(probe, device=adapter, pred_leaf=True),
                                      booster.predict(dprobe, pred_leaf=True))
        np.testing.assert_allclose(model.predict(probe, device=adapter), booster.predict(dprobe),
                                   rtol=1e-6, atol=1e-7)
        return raw

    def export(model, name):
        path = tmp_path / name
        model.save_model(str(path), quiet=True)
        return xgb.Booster(params={"device": "cpu", "nthread": 1}, model_file=str(path))

    native = fb.train(vk, train, label=labels, num_boost_round=3, quiet=True)
    check(native, export(native, "vulkan.json"))

    prior = xgb.train(dict(params, device="cpu", tree_method="hist"), dtrain, num_boost_round=3)
    path = tmp_path / "xgboost.json"
    prior.save_model(str(path))
    original = check(fb.Model.load_model(str(path), quiet=True), prior)

    continued = fb.train(vk, train, label=labels, num_boost_round=2,
                         init_model=str(path), quiet=True)
    returned = export(continued, "continued.json")
    assert returned.num_boosted_rounds() == 5
    assert continued.num_trees == 5 * params.get("num_class", 1)
    full = check(continued, returned)
    assert np.any(full != original)

    # iteration_range counts complete boosting rounds, including every output group.
    prefix = dict(output_margin=True, iteration_range=(0, 3))
    np.testing.assert_array_equal(continued.predict(probe, device=adapter, **prefix), original)
    np.testing.assert_array_equal(returned.predict(dprobe, **prefix), original)
