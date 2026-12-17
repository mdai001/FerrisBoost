"""Vulkan Exact objective, callback and continuation parity with CPU training."""

import os
import re

import numpy as np
import pytest

import ferrisboost as fb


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


@pytest.fixture
def fit(adapter, monkeypatch, capfd):
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")
    monkeypatch.setenv("FB_VULKAN_QUANTIZE", "0")

    def run(device, params, x, y, rounds, **kwargs):
        options = dict(
            device=device, gpu_math="exact", nthread=1, max_depth=2, max_bin=16,
            cols_per_block=2, seed=213, eta=0.25, min_child_weight=0.0, **params,
        )
        if device == adapter:
            options["device_quantize"] = True
        capfd.readouterr()
        model = fb.train(options, x, label=y, num_boost_round=rounds, quiet=True, **kwargs)
        log = capfd.readouterr().err
        if device == adapter:
            assert f"vk_profile device_quant rows={len(x)} " in log, log
            assert "fallback=host" not in log, log
        return model

    return run


def assert_parity(cpu, vulkan, x, adapter, tmp_path):
    expected = tmp_path / "cpu.json"
    actual = tmp_path / "vulkan.json"
    cpu.save_model(str(expected), quiet=True)
    vulkan.save_model(str(actual), quiet=True)
    assert expected.read_bytes() == actual.read_bytes()
    for flags in ({}, {"output_margin": True}, {"pred_leaf": True}):
        ref = cpu.predict(x, device="cpu", **flags)
        got = vulkan.predict(x, device=adapter, **flags)
        assert ref.shape == got.shape and ref.dtype == got.dtype
        assert np.isfinite(ref).all()
        assert ref.tobytes() == got.tobytes()
        if flags.get("output_margin"):
            assert np.ptp(ref) > 0


@pytest.mark.parametrize(
    "distribution", [None, "normal", "logistic", "extreme"],
    ids=["cox", "aft-normal", "aft-logistic", "aft-extreme"],
)
def test_weighted_survival_callback_stop(fit, adapter, tmp_path, distribution):
    rng = np.random.default_rng(385)
    x = rng.integers(0, 8, size=(259, 5)).astype("f")
    row = np.arange(len(x))
    time = 1 + x[:, 0] + x[:, -1]
    weight = (1 + row % 5).astype("f") * 0.5
    x[::17, 2] = np.nan
    if distribution is None:
        # Repeated durations include censored and observed rows at the same time.
        y = np.where(row % 3 == 0, -time, time)
        params = dict(objective="survival:cox")
        metric = "cox-nloglik"
    else:
        # Exact, interval, right and left censoring in the same evaluation set.
        lo, hi = time.copy(), time.copy()
        lo[1::4] *= 0.75
        hi[1::4] *= 1.25
        hi[2::4] = np.inf
        lo[3::4] = 0
        y = (lo, hi)
        params = dict(
            objective="survival:aft", aft_loss_distribution=distribution,
            aft_loss_distribution_scale=1.25,
        )
        metric = "aft-nloglik"

    def train(device):
        history, seen = {}, []

        def stop(i, metrics):
            return i < 2

        def observe(i, metrics):
            seen.append((i, metrics["valid"][metric]))

        model = fit(
            device, params, x, y, 5, weight=weight, evals=[(x, y, weight, "valid")],
            evals_result=history, callbacks=[stop, observe],
        )
        # The observer must still see the round that requested termination.
        assert model.num_trees == len(seen) == 3
        assert seen == list(enumerate(history["valid"][metric]))
        assert np.isfinite(history["valid"][metric]).all()
        return model, seen

    cpu, expected = train("cpu")
    vulkan, actual = train(adapter)
    assert actual == expected
    assert_parity(cpu, vulkan, x, adapter, tmp_path)


def test_graded_ranking_mean_pairs_resume(fit, adapter, tmp_path):
    # Let estimation consume the first pair seed. Continuation must advance
    # the pair sampler and the independent subsampling stream by two rounds.
    sizes = np.array([1, 5, 13, 8, 19, 4, 23, 11], dtype=np.int32)
    qid = np.repeat(np.arange(len(sizes)) * 3 + 4, sizes)
    x = np.random.default_rng(71).integers(0, 8, size=(len(qid), 5)).astype("f")
    y = ((x[:, 0] + x[:, -1]) // 4).astype("f")
    weight = np.linspace(0.5, 2, len(sizes), dtype="f")
    params = dict(
        objective="rank:ndcg", lambdarank_pair_method="mean",
        lambdarank_num_pair_per_sample=3, subsample=0.75, eval_metric="ndcg@3",
    )
    inputs = dict(qid=qid, weight=weight, evals=[(x, y, weight, "v")], eval_group=[sizes])
    full, first, rest = {}, {}, {}
    cpu = fit("cpu", params, x, y, 4, evals_result=full, **inputs)
    prior = fit(adapter, params, x, y, 2, evals_result=first, **inputs)
    resumed = fit(adapter, params, x, y, 2, init_model=prior, evals_result=rest, **inputs)
    assert prior.num_trees == 2 and resumed.num_trees == 4
    assert len(full["v"]["ndcg@3"]) == 4
    assert first["v"]["ndcg@3"] == full["v"]["ndcg@3"][:2]
    assert rest["v"]["ndcg@3"] == full["v"]["ndcg@3"][2:]
    assert_parity(cpu, resumed, x, adapter, tmp_path)


@pytest.mark.parametrize("kind", ["ranking", "multiclass"])
def test_custom_continuation_round_inputs(fit, adapter, tmp_path, kind):
    sizes = np.array([5, 7, 27, 13, 19, 32, 28], dtype=np.int32)
    x = np.random.default_rng(72).standard_normal((int(sizes.sum()), 5), dtype=np.float32)
    y = np.argmax(x[:, [0, 2, 4]], axis=1).astype("f")
    calls = []

    def objective(raw, labels, *groups):
        np.testing.assert_array_equal(labels, y)
        assert raw.dtype == np.float32 and raw.flags.c_contiguous
        calls.append(raw.copy())
        if kind == "ranking":
            assert raw.shape == y.shape and len(groups) == 1
            assert groups[0].dtype == np.uint32
            np.testing.assert_array_equal(groups[0], np.r_[0, sizes.cumsum()])
            target = labels
        else:
            assert raw.shape == (len(x), 3) and not groups
            target = np.eye(3, dtype="f")[labels.astype(np.intp)]
        return raw - target, np.ones_like(raw)

    descriptor = fb.CustomObjective(f"parity_{kind}", objective, kind=kind)
    if kind == "ranking":
        params = dict(objective="rank:pairwise", custom_objective=descriptor)
        inputs = dict(group=sizes, weight=np.linspace(0.5, 2, len(sizes), dtype="f"))
        outputs = 1
    else:
        params = dict(objective="multi:softprob", num_class=3, custom_objective=descriptor)
        inputs = dict(weight=np.linspace(0.5, 2, len(x), dtype="f"))
        outputs = 3

    cpu = fit("cpu", params, x, y, 4, **inputs)
    expected = calls.copy()
    calls.clear()
    prior = fit(adapter, params, x, y, 2, **inputs)
    assert len(calls) == 2
    path = tmp_path / "prior.json"
    prior.save_model(str(path), quiet=True)
    resumed = fit(adapter, params, x, y, 2, init_model=str(path), **inputs)
    assert len(calls) == len(expected) == 4
    assert resumed.num_trees == 4 * outputs
    assert calls[2].tobytes() == prior.predict(x, device="cpu", output_margin=True).tobytes()
    for actual, reference in zip(calls, expected):
        assert actual.tobytes() == reference.tobytes()
    assert_parity(cpu, resumed, x, adapter, tmp_path)
