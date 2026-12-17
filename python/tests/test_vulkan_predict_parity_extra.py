"""Vulkan inference on CPU-trained models at output and tree selection boundaries."""

import os
import re

import numpy as np
import pytest

import ferrisboost as fb


@pytest.fixture(scope="module")
def adapter():
    # Follow test_vulkan_stream_parity's selector, including explicit software runs.
    selected = os.environ.get("FB_TEST_VULKAN_DEVICE")
    if selected is not None:
        assert re.fullmatch(r"vulkan:\d+", selected), selected
        return selected
    try:
        devices = fb.vulkan_devices()
    except RuntimeError as exc:
        if str(exc).startswith(("load Vulkan loader", "create Vulkan instance",
                                "Vulkan 1.1 or newer is required")):
            pytest.skip("Vulkan loader unavailable")
        raise
    if not devices:
        pytest.skip("No Vulkan compute adapter")
    device = next((d for d in devices if d["type"] in (1, 2)), devices[0])
    return f"vulkan:{device['index']}"


@pytest.fixture(scope="module")
def quantiles():
    rng = np.random.default_rng(146)
    x = rng.standard_normal((384, 2), dtype=np.float32)
    y = (np.sin(3 * x[:, 0]) + x[:, 0] * x[:, 1]).astype(np.float32)
    model = fb.train(dict(device="cpu", objective="reg:quantileerror",
                          quantile_alpha=[0.2, 0.5, 0.8], max_depth=4, nthread=1),
                     x, label=y, num_boost_round=4, quiet=True)
    return model, x[97:3:-3]


def test_quantile_explanations_follow_raw_output_order(adapter, quantiles):
    model, x = quantiles
    # Give different rows different crossings. Only linked predictions are sorted.
    initial = np.tile(np.array([8, 0, -8], dtype=np.float32), (len(x), 1))
    initial[1::2] = [-8, 8, 0]
    opts = dict(iteration_range=(1, 3), strict_shape=True, base_margin=initial)
    raw = model.predict(x, device="cpu", output_margin=True, **opts)
    assert raw.shape == (len(x), 3) and (np.diff(raw, axis=1) < 0).any()
    np.testing.assert_array_equal(model.predict(x, device=adapter, output_margin=True, **opts), raw)
    np.testing.assert_array_equal(model.predict(x, device=adapter, **opts), np.sort(raw, axis=1))

    for flags in (dict(pred_contribs=True), dict(pred_contribs=True, approx_contribs=True),
                  dict(pred_interactions=True)):
        expected = model.predict(x, device="cpu", **opts, **flags)
        actual = model.predict(x, device=adapter, **opts, **flags)
        assert actual.dtype == expected.dtype == np.float32
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
        contributions = actual.sum(axis=-1) if "pred_interactions" in flags else actual
        np.testing.assert_allclose(contributions.sum(axis=-1), raw, rtol=0, atol=2e-4)

    leaves = model.predict(x, device=adapter, pred_leaf=True, **opts)
    assert leaves.shape == (len(x), 2, 3, 1)
    full = model.predict(x, device="cpu", pred_leaf=True)
    np.testing.assert_array_equal(leaves.reshape(len(x), 6), full[:, 3:9])


def test_empty_quantile_batch_preserves_output_axes(adapter, quantiles):
    model, x = quantiles
    width = x.shape[1] + 1
    for flags, shape in (
        ({}, (0, 3)),
        (dict(pred_leaf=True), (0, 2, 3, 1)),
        (dict(pred_contribs=True), (0, 3, width)),
        (dict(pred_interactions=True), (0, 3, width, width)),
    ):
        out = model.predict(x[:0], device=adapter, strict_shape=True,
                            iteration_range=(1, 3), **flags)
        assert out.shape == shape and out.dtype == np.float32


def test_root_only_tree_and_empty_range_have_distinct_bias(adapter):
    x = np.arange(48, dtype=np.float32).reshape(16, 3)
    model = fb.train(dict(device="cpu", objective="reg:squarederror", base_score=0.0,
                          max_depth=0, nthread=1), x, label=np.ones(len(x), dtype=np.float32),
                     num_boost_round=2, quiet=True)
    initial = np.arange(len(x), dtype=np.float32) / 16
    for span, count in (((1, 1), 0), ((1, 2), 1)):
        opts = dict(iteration_range=span, base_margin=initial)
        raw = model.predict(x, device="cpu", output_margin=True, **opts)
        if count:
            assert np.all(raw > initial)
        else:
            np.testing.assert_array_equal(raw, initial)
        np.testing.assert_array_equal(model.predict(x, device=adapter, **opts), raw)
        leaves = model.predict(x, device=adapter, pred_leaf=True, **opts)
        np.testing.assert_array_equal(leaves, np.zeros((len(x), count), dtype=np.float32))
        for flags in (dict(pred_contribs=True), dict(pred_interactions=True)):
            result = model.predict(x, device=adapter, **opts, **flags)
            axes = 2 if "pred_interactions" in flags else 1
            shape = (len(x),) + (x.shape[1] + 1,) * axes
            assert result.shape == shape
            expected = np.zeros(shape, dtype=np.float32)
            expected.reshape(len(x), -1)[:, -1] = raw
            np.testing.assert_allclose(result, expected, rtol=0, atol=2e-5)


def test_partial_multiclass_round_from_parquet(adapter, tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rng = np.random.default_rng(147)
    x = rng.standard_normal((300, 3), dtype=np.float32)
    x[:, 1] = 0  # Keep the unused feature's slot when columns are projected.
    y = np.digitize(x[:, 0] + x[:, 2], [-0.5, 0.5]).astype(np.float32)
    train = tmp_path / "train.parquet"
    pq.write_table(pa.table({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2], "y": y}), train)
    model = fb.train(dict(device="cpu", objective="multi:softprob", num_class=3,
                          max_depth=3, nthread=1), str(train), label="y",
                     num_boost_round=3, quiet=True)
    probe = x[::7]
    margin = rng.standard_normal((len(probe), 3), dtype=np.float32)
    path = tmp_path / "probe.parquet"
    pq.write_table(pa.table({"m2": margin[:, 2], "c": probe[:, 2], "m0": margin[:, 0],
                             "b": probe[:, 1], "m1": margin[:, 1], "a": probe[:, 0]}),
                   path, row_group_size=7)
    # Four trees include only class zero of round two. Compare file order to dense input.
    for flags in (dict(pred_contribs=True), dict(pred_contribs=True, approx_contribs=True),
                  dict(pred_interactions=True)):
        expected = model.predict(probe, device="cpu", n_trees=4, base_margin=margin, **flags)
        actual = model.predict(str(path), device=adapter, n_trees=4,
                               base_margin=["m0", "m1", "m2"], **flags)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
    leaves = model.predict(str(path), device=adapter, n_trees=4, pred_leaf=True)
    np.testing.assert_array_equal(leaves, model.predict(probe, device="cpu", pred_leaf=True)[:, :4])
    with pytest.raises(ValueError, match="whole boosting rounds"):
        model.predict(str(path), device=adapter, n_trees=4, pred_leaf=True, strict_shape=True)


def test_softmax_estimator_best_round_and_explicit_tail(adapter):
    pytest.importorskip("sklearn")
    from ferrisboost.sklearn import FerrisBoostClassifier

    rng = np.random.default_rng(148)
    x = rng.standard_normal((240, 3), dtype=np.float32)
    classes = np.array(["blue", "green", "red"])
    y = classes[x.argmax(axis=1)]
    # Identical validation features with one of each label give constant merror.
    est = FerrisBoostClassifier(device="cpu", objective="multi:softmax", n_jobs=1,
                                max_depth=3, n_estimators=5, eval_metric="merror",
                                early_stopping_rounds=1)
    est.fit(x, y, eval_set=[(np.repeat(x[:1], 3, axis=0), classes)], verbose=False)
    model = est.get_booster()
    assert model.best_iteration == 0 and model.num_trees == 6
    est.set_params(device=adapter)
    probe = x[:31]
    margin = rng.standard_normal((len(probe), 3), dtype=np.float32)
    for requested, span in ((None, (0, 1)), ((1, 0), (1, 2))):
        raw = model.predict(probe, device="cpu", output_margin=True,
                            iteration_range=span, base_margin=margin)
        exp = np.exp(raw - raw.max(axis=1, keepdims=True))
        opts = dict(iteration_range=requested, base_margin=margin)
        np.testing.assert_allclose(est.predict_proba(probe, **opts),
                                   exp / exp.sum(axis=1, keepdims=True), rtol=0, atol=1e-6)
        np.testing.assert_array_equal(est.predict(probe, strict_shape=True, **opts),
                                      classes[raw.argmax(axis=1), None])
        expected = model.predict(probe, device="cpu", iteration_range=span, pred_leaf=True)
        np.testing.assert_array_equal(est.apply(probe, iteration_range=requested), expected)
        strict = est.predict(probe, pred_leaf=True, strict_shape=True, **opts)
        np.testing.assert_array_equal(strict, expected[:, None, :, None])

    # Equal scores alone cannot detect an estimator silently falling back to CPU.
    absent = 1 + max(d["index"] for d in fb.vulkan_devices())
    est.set_params(device=f"vulkan:{absent}")
    for method in (est.predict_proba, est.apply):
        with pytest.raises((ValueError, RuntimeError), match=rf"\b{absent}\b"):
            method(probe)
