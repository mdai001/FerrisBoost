"""Vulkan Exact with explicit device quantization across column blocks and growth policies."""

import json
import os
import re

import numpy as np
import pytest

import ferrisboost as fb


@pytest.fixture(scope="module")
def adapter():
    selected = os.environ.get("FB_TEST_VULKAN_DEVICE")
    if selected is not None:
        # Let the binding report an invalid or unavailable requested adapter.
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
def fit(adapter, tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")
    # Even on small inputs the explicit parameter must win over the heuristic.
    monkeypatch.setenv("FB_VULKAN_QUANTIZE", "0")

    def run(x, y, params, *, device=adapter, rounds=2, outputs=1, **inputs):
        p = dict(
            objective="reg:squarederror", max_depth=3, max_bin=31, seed=145,
            nthread=1, eta=0.25, base_score=0.0, cols_per_block=2,
        )
        p.update(params, device=device, gpu_math="exact")
        if device == adapter:
            p["device_quantize"] = True
        else:
            p.pop("gpu_memory_budget", None)
        capfd.readouterr()
        model = fb.train(p, x, label=y, num_boost_round=rounds, quiet=True, **inputs)
        log = capfd.readouterr().err
        prior = inputs.get("init_model")
        assert model.num_trees == rounds * outputs + (prior.num_trees if prior is not None else 0)
        if device == adapter:
            assert f"vk_profile device_quant rows={len(x)} " in log, log
            assert "fallback=host" not in log, log
        path = tmp_path / "model.json"
        model.save_model(str(path), quiet=True)
        return model, path.read_bytes(), log

    return run


def margins(model, x):
    values = model.predict(x, device="cpu", output_margin=True)
    assert np.isfinite(values).all()
    assert np.ptp(values) > 0
    return values


def compare(fit, x, y, params, **inputs):
    ref, expected, _ = fit(x, y, params, device="cpu", **inputs)
    model, encoded, log = fit(x, y, params, **inputs)
    assert encoded == expected
    actual = margins(model, x)
    reference = margins(ref, x)
    assert (actual.dtype, actual.shape) == (reference.dtype, reference.shape)
    assert actual.tobytes() == reference.tobytes()
    return model, json.loads(encoded)["learner"], log


def test_forced_blocks_match_one_block(fit):
    # A tied candidate straddles a block boundary. The final singleton block
    # also contains a useful feature. The input row count is unaligned.
    rng = np.random.default_rng(317)
    x = rng.standard_normal((1027, 33), dtype=np.float32)
    x[::13, 7] = np.nan
    x[:, 8] = x[:, 7]
    y = 4 * np.nan_to_num(x[:, 7]) - x[:, -1]
    params = dict(cols_per_block=8, subsample=0.625)
    one, expected, _ = fit(x, y, dict(params, cols_per_block=x.shape[1]), rounds=3)
    many, actual, _ = fit(x, y, params, rounds=3)
    assert actual == expected
    assert margins(many, x).tobytes() == margins(one, x).tobytes()


def test_deep_wide_streaming(fit, adapter):
    # Five physical blocks, including a one-column tail. A dense frontier
    # alone needs 49 * 513 * 256 * 16 bytes, over three times the budget.
    rng = np.random.default_rng(145)
    x = np.column_stack([rng.permutation(2053) % 513 for _ in range(49)]).astype("f")
    y = 1024.0 * (x[:, 0] >= 256).astype("f") + x[:, -1]
    x[::19, 17] = np.nan
    params = dict(
        max_depth=9, max_bin=513, cols_per_block=12, gpu_memory_budget=32 << 20, reg_lambda=0.0
    )
    model, learner, log = compare(fit, x, y, params)
    tiles = re.findall(r"vk_profile stream_tiles=(\d+) ", log)
    assert tiles and min(map(int, tiles)) >= 5, log
    assert re.search(r"\blevel_submits=[1-9]", log), log
    assert "external_pairs=true" in log, log

    tree = learner["gradient_booster"]["model"]["trees"][0]
    frontier = [0]
    used = set()
    for _ in range(params["max_depth"]):
        parents = [i for i in frontier if tree["left_children"][i] >= 0]
        assert parents, "tree stopped before the deep frontier"
        used.update(tree["split_indices"][i] for i in parents)
        frontier = [tree[key][i] for i in parents for key in ("left_children", "right_children")]
    assert {0, 48} <= used
    for options in ({}, {"output_margin": True}, {"pred_leaf": True}):
        expected = model.predict(x, device="cpu", **options)
        actual = model.predict(x, device=adapter, **options)
        assert (actual.dtype, actual.shape) == (expected.dtype, expected.shape)
        assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("policy", ["depthwise", "symmetric", "lossguide"])
def test_categorical_constraints_across_blocks(fit, policy):
    # The reversed numeric copy violates monotonicity. After the root, the
    # stronger numeric distractor is forbidden and the final category wins.
    i = np.tile(np.arange(20), 16)
    a, b = (i % 2).astype("f"), ((i // 2) % 2).astype("f")
    cat = np.array([0, 1, 2, 3, np.nan], dtype="f")[i // 4]
    x = np.column_stack((1 - a, a, b, b, cat))
    y = 16 * a - 6 * b + 3 * np.isin(cat, [1, 3]).astype("f")
    params = dict(
        grow_policy=policy, max_depth=2, max_cat_to_onehot=1,
        monotone_constraints=[1, 1, 0, 0, 0],
        interaction_constraints=[[0, 1, 4], [2, 3]],
    )
    if policy == "lossguide":
        params["max_leaves"] = 3
    _, learner, _ = compare(
        fit, x, y, params, feature_types=["q", "q", "q", "q", "c"]
    )
    tree = learner["gradient_booster"]["model"]["trees"][0]
    assert tree["split_indices"][0] == 1
    nodes = tree["categories_nodes"]
    assert len(nodes) == (1 if policy == "lossguide" else 2)
    assert all(tree["split_indices"][i] == 4 for i in nodes)


def test_nested_column_sampling_and_regularization(fit):
    rng = np.random.default_rng(42)
    x = rng.standard_normal((1025, 23), dtype=np.float32)
    y = 2 * x[:, 0] - x[:, 11] + x[:, -1]
    x[::17, 0] = np.nan
    params = dict(
        cols_per_block=4, subsample=0.75, colsample_bytree=0.8,
        colsample_bylevel=0.75, colsample_bynode=0.6, alpha=2.0, max_delta_step=0.75,
    )
    model, _, _ = compare(fit, x, y, params, rounds=3)
    assert np.max(np.abs(margins(model, x))) <= 3 * 0.25 * params["max_delta_step"]


@pytest.mark.parametrize("objective", ["multi:softprob", "multi:softmax", "reg:quantileerror"])
def test_multi_output_across_blocks(fit, objective):
    rng = np.random.default_rng(81)
    x = rng.standard_normal((513, 11), dtype=np.float32)
    params = dict(objective=objective, cols_per_block=3)
    if objective.startswith("multi:"):
        params["num_class"] = 3
        y = np.argmax(x[:, [0, 5, 10]], axis=1).astype("f")
    else:
        params["quantile_alpha"] = [0.2, 0.5, 0.8]
        y = x[:, 0] + x[:, -1]
    model, _, _ = compare(fit, x, y, params, outputs=3)
    assert margins(model, x).shape == (len(y), 3)


@pytest.mark.parametrize(
    "objective,extra",
    [
        ("binary:logistic", {"scale_pos_weight": 1.5}),
        ("binary:logitraw", {}),
        ("binary:hinge", {}),
        ("reg:logistic", {}),
        ("reg:gamma", {}),
        ("reg:tweedie", {"tweedie_variance_power": 1.25}),
        ("reg:pseudohubererror", {"huber_slope": 0.75}),
        ("reg:squaredlogerror", {}),
        ("reg:expectileerror", {"expectile_alpha": 0.25}),
        ("reg:absoluteerror", {}),
        ("reg:quantileerror", {"quantile_alpha": 0.65}),
        # Keep Poisson's default nonzero max_delta_step.
        ("count:poisson", {}),
    ],
)
def test_explicit_scalar_objectives(fit, objective, extra):
    x = (np.arange(513) % 2).astype("f")[:, None].copy()
    y = x[:, 0].copy()
    if objective in ("reg:gamma", "reg:tweedie", "count:poisson"):
        y += 0.5
    params = dict(objective=objective, max_depth=1, base_score=0.5, **extra)
    compare(fit, x, y, params, rounds=3)


@pytest.mark.parametrize("method", ["uniform", "gradient_based"])
def test_weighted_sampling_and_continuation(fit, method):
    rng = np.random.default_rng(912)
    x = rng.standard_normal((2053, 9), dtype=np.float32)
    y = x[:, 0] - x[:, -1]
    x[::13, 0] = np.nan
    weight = (np.arange(len(y)) % 7).astype("f") * 0.25
    params = dict(sampling_method=method, subsample=0.625, colsample_bytree=0.75)
    _, expected, _ = fit(x, y, params, device="cpu", rounds=4, weight=weight)
    _, full, _ = fit(x, y, params, rounds=4, weight=weight)
    prior, _, _ = fit(x, y, params, weight=weight)
    _, resumed, _ = fit(x, y, params, weight=weight, init_model=prior)
    assert full == resumed == expected


def test_custom_host_gradients(fit):
    rng = np.random.default_rng(18)
    x = rng.standard_normal((513, 9), dtype=np.float32)
    y = x[:, 0] - x[:, -1]
    weight = (np.arange(len(y)) % 5).astype("f") * 0.5
    calls = []

    def objective(raw, labels):
        assert raw.dtype == labels.dtype == np.float32
        np.testing.assert_array_equal(labels, y)
        calls.append(raw.copy())
        # Squared error against -y distinguishes the callback from the
        # built-in objective. The binding applies sample weights once.
        return raw + labels, np.ones_like(labels)

    params = dict(subsample=0.75)
    ref, _, _ = fit(x, -y, params, device="cpu", rounds=3, weight=weight)
    params["custom_objective"] = fb.CustomObjective("negative_target", objective)

    def train(**kw):
        calls.clear()
        model, encoded, _ = fit(x, y, params, rounds=3, weight=weight, **kw)
        assert len(calls) == 3
        np.testing.assert_array_equal(calls[0], np.zeros_like(y))
        for i in (1, 2):
            prefix = model.predict(x, device="cpu", output_margin=True, iteration_range=(0, i))
            np.testing.assert_array_equal(calls[i], prefix)
        np.testing.assert_array_equal(margins(model, x), margins(ref, x))
        return encoded

    expected = train(device="cpu")
    assert train() == expected
    assert train() == expected


@pytest.mark.parametrize(
    "objective,sizes,method,pairs,unbiased",
    [
        pytest.param("rank:pairwise", [3, 257, 4], "mean", 3, False, id="pairwise-mean"),
        pytest.param("rank:map", [3, 257, 4], "topk", 3, False, id="map-topk"),
        pytest.param("rank:ndcg", [3, 257, 4], "topk", 3, False, id="query-257"),
        pytest.param("rank:ndcg", [5, 263, 7], "mean", 3, False, id="long-mean-query"),
        pytest.param("rank:ndcg", [7, 13, 5], "mean", 257, False, id="mean-257-pairs"),
        pytest.param("rank:ndcg", [257, 257], "mean", 3, True, id="unbiased-long-mean"),
        pytest.param("rank:ndcg", [257, 257], "topk", 257, True, id="bias-257-positions"),
    ],
)
def test_large_ranking(fit, objective, sizes, method, pairs, unbiased):
    group = np.asarray(sizes, dtype=np.int32)
    pos = np.concatenate([np.arange(n) for n in sizes])
    query = np.repeat(np.arange(len(group)), group)
    # A single possible cut keeps the numerical comparison independent of
    # split ties. Opposite preferences make dropped query weights observable.
    x = (pos % 2).astype("f")[:, None].copy()
    y = (x[:, 0] != (query % 2)).astype("f")
    weight = np.where(np.arange(len(group)) % 2, 2.0, 0.25).astype("f")
    params = dict(
        objective=objective, max_depth=1, min_child_weight=0.0,
        lambdarank_pair_method=method, lambdarank_num_pair_per_sample=pairs,
        lambdarank_unbiased=unbiased,
    )
    _, learner, _ = compare(fit, x, y, params, group=group, weight=weight)
    if unbiased:
        # Mean tracks at most 32 positions. Top-k tracks the requested cutoff.
        positions = min(max(sizes), 32) if method == "mean" else pairs
        for key in ("ti+", "tj-"):
            bias = np.asarray(learner["objective"][key], dtype="f")
            assert bias.shape == (positions,)
            assert np.isfinite(bias).all()
