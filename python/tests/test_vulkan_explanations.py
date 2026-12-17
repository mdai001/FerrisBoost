"""Public Vulkan explanations against CPU models, without CUDA or XGBoost."""
import numpy as np
import pytest

import ferrisboost as fb


SHAP_ATOL = 2e-5
KINDS = {
    "exact": {"pred_contribs": True},
    "approx": {"pred_contribs": True, "approx_contribs": True},
    "interactions": {"pred_interactions": True},
}


@pytest.fixture(scope="module")
def adapters():
    try:
        devices = fb.vulkan_devices()
    except RuntimeError as error:
        if str(error).startswith(("load Vulkan loader", "create Vulkan instance",
                                  "Vulkan 1.1 or newer is required")):
            pytest.skip("Vulkan loader or driver unavailable")
        raise
    # Enumeration already checks the Vulkan version and compute queue. Never
    # use an explanation call as the availability probe.
    selectors = [f"vulkan:{d['index']}" for d in devices if d["type"] != 4]
    if not selectors:
        pytest.skip("No Vulkan GPU available")
    return selectors


@pytest.fixture(scope="module", params=[1, 3], ids=["binary", "multiclass-categorical"])
def example(request):
    groups = request.param
    rng = np.random.default_rng(127)
    x = rng.standard_normal((768, 5), dtype=np.float32)
    x[:, 1] = rng.integers(0, 40, len(x))
    x[:, 3] = 0  # Unused interior feature must keep its output slot.
    x[::11, 1] = np.nan
    x[::7, 4] = np.nan
    group = x[:, 1] < 20 if groups == 1 else np.isin(x[:, 1] % 4, [0, 2])
    signal = np.where(group, 1.4, -1.4) + np.nan_to_num(x[:, 4], nan=-2.0)
    signal += 0.7 * x[:, 0] * x[:, 2]
    params = dict(device="cpu", max_depth=4, nthread=1, seed=127)
    if groups == 1:
        feature_types = None
        params.update(objective="binary:logistic", base_score=0.35)
        y = signal > 0
    else:
        feature_types = ["q", "c", "q", "q", "q"]
        params.update(objective="multi:softprob", num_class=groups)
        y = np.digitize(signal, [-0.9, 0.9])
    model = fb.train(params, x, label=y.astype(np.float32), num_boost_round=5,
                     feature_types=feature_types, quiet=True)
    probe = x[::3][:131].copy()
    probe[::9, 1] = 45  # Valid code absent from training.
    probe[1::5, 4] = -999
    probe[2, :] = np.nan
    return model, probe[::-1], groups


@pytest.mark.parametrize("kind", tuple(KINDS))
@pytest.mark.parametrize("sliced", [False, True], ids=["full", "strict-range"])
def test_explanations_against_cpu(adapters, example, kind, sliced):
    model, x, groups = example
    n, width = x.shape
    axes = (n, groups) if sliced or groups > 1 else (n,)
    options = {"strict_shape": sliced}
    if sliced:
        options.update(iteration_range=(1, 4),
                       base_margin=np.linspace(-1, 1, n * groups, dtype=np.float32).reshape(axes))
    # Normalize the sentinel independently of the Vulkan input path.
    clean = np.where(x == -999, np.float32(np.nan), x)
    expected = model.predict(clean, device="cpu", **KINDS[kind], **options)
    margin = model.predict(clean, device="cpu", output_margin=True, **options)
    assert margin.shape == axes
    interactions = kind == "interactions"
    shape = axes + (width + 1,) * (2 if interactions else 1)
    if interactions:
        exact = model.predict(clean, device="cpu", pred_contribs=True, **options)
        # A diagonal-only implementation would satisfy the row sums.
        i, j = np.triu_indices(width, 1)
        assert np.any(expected[..., i, j] != 0)
    else:
        assert np.any(expected[..., 1] != 0)
    for device in adapters:
        kwargs = dict(device=device, missing=-999.0, **KINDS[kind], **options)
        got = model.predict(x, **kwargs)
        assert got.shape == expected.shape == shape
        assert got.dtype == expected.dtype == np.float32
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, expected, rtol=0, atol=SHAP_ATOL, err_msg=device)
        again = model.predict(x, **kwargs)
        np.testing.assert_array_equal(got.view(np.uint32), again.view(np.uint32))
        if interactions:
            np.testing.assert_allclose(got, got.swapaxes(-1, -2), rtol=0, atol=1e-6)
            assert not np.any(got[..., -1, :-1]) and not np.any(got[..., :-1, -1])
            assert not np.any(got[..., 3, :]) and not np.any(got[..., :, 3])
            contribs = got.sum(axis=-1)
            np.testing.assert_allclose(contribs, exact, rtol=0, atol=1e-4)
            bias = got[..., -1, -1]
        else:
            assert not np.any(got[..., 3])
            contribs = got
            bias = got[..., -1]
        np.testing.assert_allclose(contribs.sum(axis=-1), margin, rtol=0, atol=2e-4)
        # Only the supplied base margin varies between rows of the bias term.
        offset = bias - options.get("base_margin", 0)
        np.testing.assert_allclose(offset - offset[0], 0, rtol=0, atol=SHAP_ATOL)


def _stump(width):
    x = np.zeros((16, width), dtype=np.float32)
    x[1::2, -1] = 1
    model = fb.train(dict(objective="reg:squarederror", device="cpu", max_depth=1,
                          max_bin=2, nthread=1), x, label=x[:, -1].copy(),
                     num_boost_round=1, quiet=True)
    return model, x


@pytest.mark.parametrize("kind", tuple(KINDS))
def test_explanations_require_selected_device(adapters, kind):
    model, x = _stump(2)
    absent = 1 + max(d["index"] for d in fb.vulkan_devices())
    with pytest.raises((ValueError, RuntimeError), match=rf"(?i)(device|index|ordinal).*{absent}\b"):
        model.predict(x, device=f"vulkan:{absent}", **KINDS[kind])


def test_interactions_reject_approximation(adapters):
    model, x = _stump(2)
    for device in adapters:
        with pytest.raises(ValueError, match="approx_contribs"):
            model.predict(x, device=device, pred_interactions=True, approx_contribs=True)


def test_interactions_keep_row_order_across_files(adapters, tmp_path):
    # Just over 16 MiB of float32 output, with uneven file lengths and a
    # distinct bias per row. Only the final feature is needed for scoring.
    rows = np.zeros((1027, 64), dtype=np.float32)
    rows[1::2, -1] = 1
    names = ",".join(f"col{i}" for i in range(rows.shape[1]))
    train = tmp_path / "train.csv"
    np.savetxt(train, np.column_stack((rows[:32], rows[:32, -1])), delimiter=",",
               header=names + ",label", comments="", fmt="%d")
    model = fb.train(dict(objective="reg:squarederror", device="cpu", max_depth=1, nthread=1),
                     str(train), label="label", num_boost_round=2, quiet=True)
    margin = np.arange(len(rows), dtype=np.float32) / 1024
    data = np.column_stack((rows, margin))
    paths = []
    for i, part in enumerate((data[:37], data[37:])):
        path = tmp_path / f"part{i}.csv"
        np.savetxt(path, part, delimiter=",", header=names + ",offset", comments="", fmt="%.9g")
        paths.append(str(path))
    options = dict(pred_interactions=True, n_trees=1)
    cpu = model.predict(rows, device="cpu", base_margin=margin, **options)
    for device in adapters:
        # The array alone exceeds the host chunk size even if a file reader
        # happens to split both files into smaller batches.
        for source, initial in ((rows, margin), (paths, "offset")):
            got = model.predict(source, device=device, base_margin=initial, **options)
            assert got.shape == cpu.shape == (len(rows), 65, 65)
            assert got.dtype == cpu.dtype == np.float32
            for start in range(0, len(rows), 64):
                block = slice(start, start + 64)
                np.testing.assert_allclose(got[block], cpu[block], rtol=0, atol=SHAP_ATOL)


def test_interactions_reject_one_oversized_row(adapters):
    # Including bias, one output row would require 2**32 bytes, beyond
    # Vulkan's uint32 maxStorageBufferRange. Never build a CPU reference here.
    model, x = _stump(32767)
    diagnostic = r"(?i)(?:one|single|per)[ -].*row|row.*(?:fit|limit|exceed|large|budget|range)"
    for device in adapters:
        with pytest.raises((ValueError, RuntimeError, MemoryError), match=diagnostic):
            model.predict(x[:1], device=device, pred_interactions=True)


def test_approx_modifier_alone_respects_device(adapters):
    model, x = _stump(2)
    absent = 1 + max(d["index"] for d in fb.vulkan_devices())
    with pytest.raises((ValueError, RuntimeError), match=rf"(?i)(device|index|ordinal).*{absent}\b"):
        model.predict(x, device=f"vulkan:{absent}", approx_contribs=True)
