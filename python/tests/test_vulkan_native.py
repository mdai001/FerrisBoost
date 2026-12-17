"""Exactness checks for native Vulkan dispatch. Requires a local GPU."""
import json
import re
import sys

import numpy as np
import pytest

import ferrisboost as fb


@pytest.fixture(scope="module")
def adapter():
    try:
        devices = fb.vulkan_devices()
    except RuntimeError as error:
        if str(error).startswith(("load Vulkan loader", "create Vulkan instance",
                                  "Vulkan 1.1 or newer is required")):
            pytest.skip("Vulkan loader or driver unavailable")
        raise
    for device in devices:
        if device["type"] in (1, 2):
            return f"vulkan:{device['index']}"
    pytest.skip("No integrated or discrete Vulkan GPU")


def test_mixed_width_histogram_exact(adapter, tmp_path, capfd, monkeypatch):
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")
    devices = {d["index"]: d["type"] for d in fb.vulkan_devices()}
    discrete = devices[int(adapter.split(":")[1])] == 2
    # Exercise shared sums at the root and single-tile stores below it.
    # With wide cuts the rounded features still use narrow bins.
    rng = np.random.default_rng(661)
    x = rng.standard_normal((70004, 28), dtype=np.float32)
    x[:, :5] = np.rint(3 * x[:, :5])
    y = (x[:, 0] + x[:, 5] + x[:, 13] > x[:, 8]).astype(np.float32)
    x[::13, 5] = np.nan
    x[:, -1] = x[:, 0]
    for bins in (255, 1000):
        params = dict(objective="binary:logistic", gpu_math="exact", nthread=4,
                      max_depth=6, max_bin=bins, cols_per_block=32, seed=661,
                      subsample=0.6, colsample_bytree=0.6)
        outputs = []
        for device in ("cpu", adapter):
            model = fb.train(dict(params, device=device), x, label=y,
                             num_boost_round=1, quiet=True)
            path = tmp_path / f"{bins}-{device.split(':')[0]}.json"
            model.save_model(str(path), quiet=True)
            outputs.append(path.read_bytes())
        assert outputs[0] == outputs[1], (adapter, bins)
        log = capfd.readouterr().err
        if discrete:
            # ReBAR must not opt a discrete GPU out of device-local columns.
            assert "mapped_columns=false" in log, log


@pytest.mark.parametrize("experimental", [False, True])
def test_native_sampled_tree_matches_cpu(adapter, experimental, tmp_path, monkeypatch):
    # Exercise a partial quantization workgroup and several partition tiles.
    # Missing values and duplicate columns stress the exact split tie order.
    rng = np.random.default_rng(661)
    x = rng.normal(size=(16419, 8)).astype(np.float32)
    x[::13, 2] = np.nan
    x[:, 5] = x[:, 0]
    y = ((x[:, 0] > 0) | ((x[:, 1] > 0) & (x[:, 2] > 0))).astype(np.float32)
    params = dict(objective="binary:logistic", gpu_math="exact", max_depth=5,
                  max_bin=31, cols_per_block=2, seed=123, subsample=0.6,
                  colsample_bytree=0.8, nthread=2)
    monkeypatch.setitem(sys.modules, "vulkan", None)
    monkeypatch.setitem(sys.modules, "ferrisboost._vulkan", None)
    for switch in ("MARKS", "LEAF", "QUANTIZE"):
        monkeypatch.setenv(f"FB_VULKAN_{switch}", "1" if experimental else "0")
    models = []
    for name, device in (("cpu", "cpu"), ("gpu", adapter)):
        model = fb.train(dict(params, device=device), x, label=y, num_boost_round=4, quiet=True)
        path = tmp_path / f"{name}.json"
        model.save_model(str(path), quiet=True)
        models.append(path.read_bytes())
    assert models[0] == models[1]
    # Reuse the trained model, but change input order to catch stale row data.
    for data in (x, np.ascontiguousarray(x[::-1])):
        expected = model.predict(data, device="cpu", output_margin=True)
        actual = model.predict(data, device=adapter, output_margin=True)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()


def test_sampled_cached_columns(adapter, tmp_path, monkeypatch):
    """Reusing metadata and gradient storage must preserve every training row."""
    monkeypatch.setenv("FB_VULKAN_QUANTIZE", "1")
    monkeypatch.setenv("FB_VULKAN_MARKS", "0")
    monkeypatch.setenv("FB_VULKAN_LEAF", "0")
    rng = np.random.default_rng(661)
    x = rng.standard_normal((70004, 8)).astype(np.float32)
    x[:, :4] = np.rint(3 * x[:, :4])
    x[rng.random(x.shape) < 0.08] = np.nan
    values = np.nan_to_num(x, nan=-2.0)
    score = values[:, :4].sum(axis=1) / 3 + values[:, 4:].sum(axis=1)
    y = (score + rng.standard_normal(len(x)) > 0).astype(np.float32)
    # Mixed u8 and u16 bins, duplicate split candidates and changing column samples.
    x = np.repeat(x, 2, axis=1)
    params = dict(objective="binary:logistic", gpu_math="exact", max_depth=6,
                  max_bin=1000, cols_per_block=32, subsample=0.6,
                  colsample_bytree=0.6, seed=661, nthread=2)
    models = []
    for name, device in (("cpu", "cpu"), ("gpu", adapter)):
        model = fb.train(dict(params, device=device), x, label=y, num_boost_round=3, quiet=True)
        path = tmp_path / f"{name}.json"
        model.save_model(str(path), quiet=True)
        models.append(path.read_bytes())
    assert models[0] == models[1]


def test_weighted_cached_tree_stop(adapter, tmp_path, monkeypatch):
    """A cancelled fit must not carry any cached tree state into a new fit."""
    monkeypatch.setenv("FB_VULKAN_QUANTIZE", "1")
    monkeypatch.setenv("FB_VULKAN_LEAF", "0")
    rng = np.random.default_rng(9317)
    x = rng.standard_normal((32772, 12), dtype=np.float32)
    y = (x[:, 0] + x[:, 1] > x[:, 2]).astype(np.float32)
    w = rng.uniform(0.1, 2.0, size=len(x)).astype(np.float32)
    params = dict(objective="binary:logistic", gpu_math="exact", max_depth=6,
                  max_bin=1000, cols_per_block=32, subsample=0.6,
                  colsample_bytree=0.6, seed=661, nthread=2)
    for rounds in (4, 2):
        cpu = fb.train(dict(params, device="cpu"), x, label=y, weight=w,
                       num_boost_round=rounds, quiet=True)
        gpu = fb.train(dict(params, device=adapter), x, label=y, weight=w,
                       num_boost_round=8, quiet=True,
                       callbacks=[lambda i, metrics: i + 1 < rounds])
        assert gpu.num_trees == rounds
        for name, model in (("cpu", cpu), ("gpu", gpu)):
            model.save_model(str(tmp_path / f"{name}.json"), quiet=True)
        assert (tmp_path / "cpu.json").read_bytes() == (tmp_path / "gpu.json").read_bytes()


@pytest.mark.parametrize(
    ("dual", "compute_only"),
    [("0", "0"), ("1", "0"), ("0", "1"), ("1", "1")],
)
def test_frontier_exact_matches_cpu_with_optional_dual_queue(
    adapter, tmp_path, monkeypatch, dual, compute_only
):
    """Exact frontier and queue scheduling retain model, split and margin identity."""
    rng = np.random.default_rng(661)
    n = 40064
    group = np.repeat(np.arange(2, dtype=np.int32), n // 2)
    rng.shuffle(group)
    condition = np.zeros(n, dtype=np.int32)
    for value, fraction in ((0, 0.5), (1, 0.1)):
        rows = np.flatnonzero(group == value)
        rng.shuffle(rows)
        condition[rows[: int(len(rows) * fraction)]] = 1
    special = (group == 1) & (condition == 0) & (np.arange(n) % 16 == 0)

    x = np.empty((n, 12), dtype=np.float32)
    x[:, 0] = group * 2 - 1
    x[:, 1] = condition
    x[:, 2] = x[:, 0]  # duplicate tied group candidate
    x[:, 3] = x[:, 1]  # duplicate tied condition candidate
    x[:, 4:8] = rng.integers(-3, 4, size=(n, 4))
    x[:, 4] = special
    x[:, 6] = x[:, 4]  # duplicate candidate encourages an asymmetric fifth leaf
    x[:, 8:] = rng.standard_normal((n, 4), dtype=np.float32)
    y = np.where(group == 0, condition, 1 - condition).astype(np.float32)
    y[special] = 0

    monkeypatch.setitem(sys.modules, "vulkan", None)
    monkeypatch.setitem(sys.modules, "ferrisboost._vulkan", None)
    monkeypatch.setenv("FB_VULKAN_FRONTIER", "1")
    monkeypatch.setenv("FB_VULKAN_QUANTIZE", "1")
    monkeypatch.setenv("FB_VULKAN_LEAF", "0")
    monkeypatch.setenv("FB_VULKAN_DUAL", dual)
    monkeypatch.setenv("FB_VULKAN_COMPUTE_FAMILY", compute_only)

    params = dict(
        objective="binary:logistic",
        gpu_math="exact",
        max_depth=6,
        max_leaves=5,
        max_bin=1000,
        cols_per_block=4,
        subsample=1.0,
        colsample_bytree=0.8,
        seed=661,
        nthread=2,
    )
    cpu = fb.train(dict(params, device="cpu"), x, label=y, num_boost_round=3, quiet=True)
    gpu = fb.train(dict(params, device=adapter), x, label=y, num_boost_round=3, quiet=True)
    cpu_path, gpu_path = tmp_path / "frontier-cpu.json", tmp_path / "frontier-vulkan.json"
    cpu.save_model(str(cpu_path), quiet=True)
    gpu.save_model(str(gpu_path), quiet=True)
    assert cpu_path.read_bytes() == gpu_path.read_bytes()

    trees = json.loads(gpu_path.read_text())["learner"]["gradient_booster"]["model"]["trees"]
    left, right = trees[0]["left_children"], trees[0]["right_children"]
    split, hess = trees[0]["split_indices"], trees[0]["sum_hessian"]
    assert left[0] >= 0 and right[0] >= 0
    assert split[0] in (0, 2)
    assert hess[left[0]] == hess[right[0]]  # exact 20,032 / 20,032 root partition
    assert any(
        left[node] >= 0
        and split[node] in (1, 3)
        and hess[right[node]] < hess[left[node]] * 0.25
        for node in range(len(left))
    )  # right-smaller 10% condition branch

    def leaf_depths(tree):
        depths, stack = [], [(0, 0)]
        while stack:
            node, depth = stack.pop()
            if tree["left_children"][node] == -1:
                depths.append(depth)
            else:
                stack.append((tree["left_children"][node], depth + 1))
                stack.append((tree["right_children"][node], depth + 1))
        return depths

    depths = leaf_depths(trees[0])
    assert 5 == len(depths) <= params["max_leaves"]
    assert max(depths) > min(depths)  # asymmetric tree pruned at max_leaves
    assert all(
        sum(child == -1 for child in tree["left_children"]) <= params["max_leaves"]
        for tree in trees
    )

    expected = cpu.predict(x, device="cpu", output_margin=True)
    actual = gpu.predict(x, device=adapter, output_margin=True)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


@pytest.fixture(scope="module")
def frontier_queue_reference(tmp_path_factory):
    """Shared exact CPU reference for the queue-count frontier cases."""
    rng = np.random.default_rng(20261213)
    n = 40064
    numeric = rng.standard_normal((n, 19), dtype=np.float32)
    numeric[::97, 0] = np.nan
    numeric[:, 1] = numeric[:, 0]  # tied numeric split candidates
    numeric[:, 3] = numeric[:, 2]
    numeric[::113, 4] = np.nan
    small = rng.integers(0, 6, size=(n, 3)).astype(np.float32)
    small[::89, 2] = np.nan
    x = np.column_stack((numeric, small)).astype(np.float32, copy=False)

    signal = np.nan_to_num(numeric[:, 0], nan=-1.25)
    secondary = np.nan_to_num(numeric[:, 4], nan=0.0)
    rare = (small[:, 0] == 4) & (small[:, 1] <= 1)
    y = ((signal > 0.15) | ((signal > -1.1) & (secondary > 0.7) & rare))
    y = y.astype(np.float32)
    params = dict(
        objective="binary:logistic",
        gpu_math="exact",
        max_depth=6,
        max_bin=1000,
        cols_per_block=32,
        subsample=0.6,
        colsample_bytree=0.85,
        seed=661,
        nthread=2,
    )
    cpu = fb.train(dict(params, device="cpu"), x, label=y,
                   num_boost_round=5, quiet=True)
    path = tmp_path_factory.mktemp("frontier-queue-reference") / "cpu.json"
    cpu.save_model(str(path), quiet=True)
    return x, y, params, path.read_bytes(), cpu.predict(
        x, device="cpu", output_margin=True
    ).tobytes()


@pytest.mark.parametrize("queues", ["1", "2", "4", "8", "auto"])
def test_frontier_exact_matches_cpu_across_queue_counts(
    adapter, frontier_queue_reference, tmp_path, monkeypatch, queues
):
    """Warm resident frontiers stay bit-exact across supported queue settings."""
    x, y, params, expected_model, expected_margin = frontier_queue_reference
    monkeypatch.setitem(sys.modules, "vulkan", None)
    monkeypatch.setitem(sys.modules, "ferrisboost._vulkan", None)
    monkeypatch.setenv("FB_VULKAN_FRONTIER", "1")
    monkeypatch.setenv("FB_VULKAN_QUANTIZE", "1")
    monkeypatch.setenv("FB_VULKAN_LEAF", "0")
    monkeypatch.delenv("FB_VULKAN_DUAL", raising=False)
    monkeypatch.setenv("FB_VULKAN_QUEUES", queues)

    gpu = fb.train(dict(params, device=adapter), x, label=y,
                   num_boost_round=5, quiet=True)
    path = tmp_path / f"frontier-vulkan-queues-{queues}.json"
    gpu.save_model(str(path), quiet=True)
    assert path.read_bytes() == expected_model
    assert gpu.predict(x, device=adapter, output_margin=True).tobytes() == expected_margin


def test_wide_resident_queue_selection(adapter, tmp_path, monkeypatch):
    """Exercise automatic splitting beyond eight full histogram workgroups."""
    for name in ("QUEUES", "DUAL", "COMPUTE_FAMILY"):
        monkeypatch.delenv(f"FB_VULKAN_{name}", raising=False)
    rng = np.random.default_rng(205)
    x = rng.standard_normal((32768, 151), dtype=np.float32)
    x[:, -3:] = np.rint(x[:, -3:] * 3)
    x[::101, 4] = np.nan
    x[:, 105] = x[:, 0]
    y = (x[:, 0] + x[:, 92] - x[:, -1] + rng.standard_normal(len(x)) > 0).astype("f4")
    params = dict(objective="binary:logistic", max_depth=5, cols_per_block=256,
                  max_bin=1000, gpu_math="exact", subsample=0.6,
                  colsample_bytree=0.94, nthread=4, seed=661)
    models, margins = [], []
    for name, device in (("cpu", "cpu"), ("gpu", adapter)):
        model = fb.train(dict(params, device=device), x, label=y,
                         num_boost_round=10, quiet=True)
        path = tmp_path / f"{name}.json"
        model.save_model(str(path), quiet=True)
        models.append(path.read_bytes())
        margins.append(model.predict(x, device=device, output_margin=True).tobytes())
    assert models[0] == models[1]
    assert margins[0] == margins[1]

@pytest.mark.parametrize("last_width", [4, 5])
def test_small_feature_block_ties(adapter, tmp_path, last_width):
    """The 64-bin tile boundary must preserve cut and missing-value ties."""
    rng = np.random.default_rng(671)
    x = rng.integers(0, 4, size=(16423, 16)).astype(np.float32)
    x[:, -1] = rng.integers(0, last_width, size=len(x))
    x[:, 12] = x[:, 0]
    x[::13, 1] = np.nan
    y = ((x[:, 0] + x[:, 2] + x[:, 7] + np.nan_to_num(x[:, 1], nan=4)
          + x[:, -1] + rng.standard_normal(len(x))) > 7).astype(np.float32)
    params = dict(objective="binary:logistic", gpu_math="exact", max_depth=6,
                  max_bin=1000, cols_per_block=64, seed=671, nthread=2)
    outputs = []
    for device in ("cpu", adapter):
        model = fb.train(dict(params, device=device), x, label=y, num_boost_round=4, quiet=True)
        path = tmp_path / "model.json"
        model.save_model(str(path), quiet=True)
        outputs.append((path.read_bytes(),
                        model.predict(x, device=device, output_margin=True).tobytes(),
                        model.predict(x, device=device, pred_leaf=True).tobytes()))
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("rows,widths,case", [
    pytest.param(n, [3] * 5, "tile", id=f"rows-{n}") for n in (1023, 1024, 1025)
] + [
    # Keep every column to exercise both sides of a narrow tile boundary.
    pytest.param(1025, [3] * 7 + [bins - 21], "boundary", id=f"bins-{bins}")
    for bins in (254, 255, 256)
] + [
    (8193, [3] * 8, "hot"),
    (4097, [3, 311, 3, 7, 3, 509, 2, 3, 11, 3], "mixed"),
    (4097, [3] * 48, "stream"),
    # Partial four-column tiles and stripes, with remapped slots and ties.
    (4097, [255, 173] * 111 + [255], "batch"),
    (4097, [255, 173] * 111 + [255], "batch_stream"),
])
def test_narrow(adapter, rows, widths, case, tmp_path, capfd, monkeypatch):
    monkeypatch.setitem(sys.modules, "vulkan", None)
    monkeypatch.setitem(sys.modules, "ferrisboost._vulkan", None)
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")
    rng = np.random.default_rng(661)
    x = rng.integers(0, widths, size=(rows, len(widths))).astype(np.float32)
    if case == "hot":
        x[rng.random(x.shape) < 0.96] = 0
    x[rng.random(x.shape) < 0.06] = np.nan
    # Preserve every finite bin despite skew and missing rows.
    for col, width in enumerate(widths):
        x[:width, col] = rng.permutation(width)
    x[37::37, 0] = np.nan
    x[:, 2] = x[:, 0]  # tied splits, including missing direction
    values = np.nan_to_num(x, nan=-2.0) / np.asarray(widths)
    score = values[:, 0] + values[:, -1] + values.mean(axis=1) + rng.normal(0, 0.1, rows)
    y = (score > np.median(score)).astype(np.float32)

    batch = case in ("batch", "batch_stream")
    sampled = batch or case in ("mixed", "stream")
    stream = case in ("stream", "batch_stream")
    params = dict(objective="binary:logistic", gpu_math="exact", max_bin=1000,
                  max_depth=9 if stream else 5, cols_per_block=135 if batch else 16,
                  nthread=2,
                  seed=661, subsample=0.6 if sampled else 1.0,
                  colsample_bytree=0.6 if sampled else 1.0)

    def fit(device, run=0):
        # Depth 9 excludes the resident frontier. An explicit budget enables tiles.
        budget = {"gpu_memory_budget": 64 << 20} if stream and device != "cpu" else {}
        model = fb.train(dict(params, device=device, **budget), x, label=y,
                         num_boost_round=3, quiet=True)
        assert model.num_trees == 3
        path = tmp_path / f"{device.split(':')[0]}-{run}.json"
        model.save_model(str(path), quiet=True)
        return model, path.read_bytes()

    cpu, expected = fit("cpu")
    for run in range(2 if sampled else 1):
        gpu, actual = fit(adapter, run)
        log = capfd.readouterr().err
        assert re.search(r"\blevel_submits=[1-9]", log), log
        if stream:
            tiles = re.findall(r"vk_profile stream_tiles=(\d+)", log)
            assert tiles and min(map(int, tiles)) >= 2, log
        assert actual == expected
        for opts in ({}, {"output_margin": True}, {"pred_leaf": True}):
            a = cpu.predict(x, device="cpu", **opts)
            b = gpu.predict(x, device=adapter, **opts)
            assert (a.dtype, a.shape) == (b.dtype, b.shape), opts
            assert a.tobytes() == b.tobytes(), opts


def test_dense_stream_paired_cuts(adapter, tmp_path, capfd, monkeypatch):
    """Exercise odd feature tails, repeated cuts and a packed parent bank."""
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")
    rng = np.random.default_rng(661)
    rows, columns = 2053, 48
    # All columns are complete. Keep the final bin of each odd-width
    # feature populated and put an identical feature on another tile.
    x = np.column_stack([rng.permutation(rows) % (513 if i % 2 == 0 else 257)
                         for i in range(columns)]).astype(np.float32)
    x[:, -1] = x[:, 0]
    y = (x[:, 0] + x[:, 1] + rng.normal(0, 64, rows) > 384).astype(np.float32)
    params = dict(objective="binary:logistic", gpu_math="exact", max_depth=9,
                  max_bin=513, cols_per_block=96, nthread=2, seed=661, subsample=0.6)
    cpu = fb.train(dict(params, device="cpu"), x, label=y, num_boost_round=3, quiet=True)
    gpu = fb.train(dict(params, device=adapter, gpu_memory_budget=32 << 20),
                   x, label=y, num_boost_round=3, quiet=True)
    log = capfd.readouterr().err
    assert re.search(r"stream_tiles=\d+ tile_columns=\d+ packed=true", log), log
    expected, actual = tmp_path / "cpu.json", tmp_path / "gpu.json"
    cpu.save_model(str(expected), quiet=True)
    gpu.save_model(str(actual), quiet=True)
    assert actual.read_bytes() == expected.read_bytes()
    for opts in ({}, {"output_margin": True}, {"pred_leaf": True}):
        a = cpu.predict(x, device="cpu", **opts)
        b = gpu.predict(x, device=adapter, **opts)
        assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())


@pytest.mark.parametrize("sample,blocks", [(0.6, 1), (1.0, 3), (0.001, 3)])
def test_device_root_rows(adapter, tmp_path, capfd, monkeypatch, sample, blocks):
    """Verify compact and identity roots, including an odd final group."""
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")
    monkeypatch.setenv("FB_VULKAN_QUANTIZE", "1")
    monkeypatch.setenv("FB_VULKAN_LEAF", "0")
    rng = np.random.default_rng(133)
    x = rng.normal(size=(16513, 12)).astype(np.float32)
    x[::23, 2] = np.nan
    y = (x[:, 0] + x[:, 7] > 0).astype(np.float32)
    params = dict(objective="binary:logistic", gpu_math="exact", max_depth=4,
                  cols_per_block=12 // blocks, max_bin=63, subsample=sample,
                  seed=64, nthread=2, min_child_weight=100 if sample < 0.01 else 1)
    expected, actual = tmp_path / "cpu.json", tmp_path / "gpu.json"
    cpu = fb.train(dict(params, device="cpu"), x, label=y, num_boost_round=4, quiet=True)
    gpu = fb.train(dict(params, device=adapter), x, label=y, num_boost_round=4, quiet=True)
    log = capfd.readouterr().err
    if "vk_profile device_quant" in log:
        expected_size = 40 if "sampled=true" in log else 20
        assert f"device_root=true readback_bytes={expected_size}" in log, log
    cpu.save_model(str(expected), quiet=True)
    gpu.save_model(str(actual), quiet=True)
    assert actual.read_bytes() == expected.read_bytes()
    assert gpu.predict(x, output_margin=True).tobytes() == cpu.predict(x, output_margin=True).tobytes()



@pytest.mark.parametrize(
    ("subsample", "budget_mib"),
    [(1.0, None), (0.6, None), (0.001, None), (0.6, 22)],
)
def test_native_exact_sampled_rows_weighted_odd(adapter, tmp_path, monkeypatch,
                                                subsample, budget_mib):
    """Exact row sampling keeps CPU identity across weighted streaming fallback."""
    monkeypatch.setitem(sys.modules, "vulkan", None)
    monkeypatch.setitem(sys.modules, "ferrisboost._vulkan", None)
    monkeypatch.setenv("FB_VULKAN_QUANTIZE", "1")
    monkeypatch.setenv("FB_VULKAN_LEAF", "0")

    rng = np.random.default_rng(0x5EEDC0DE)
    rows, columns = 32771, 32
    x = rng.standard_normal((rows, columns), dtype=np.float32)
    x[3, :3] = (100000.0, -100000.0, 50000.0)
    y = (x[:, 0] - 0.5 * x[:, 1] + 0.25 * x[:, 2] > 0).astype(np.float32)
    weight = rng.uniform(0.25, 2.0, size=rows).astype(np.float32)
    weight[::29] = 0.0
    weight[3] = 10000.0

    params = dict(objective="binary:logistic", gpu_math="exact", max_depth=6,
                  max_bin=1000, cols_per_block=32, seed=0x5EEDC0DE,
                  subsample=subsample, colsample_bytree=1.0, nthread=2)
    cpu = fb.train(dict(params, device="cpu"), x, label=y, weight=weight,
                   num_boost_round=4, quiet=True)
    gpu_params = dict(params, device=adapter)
    if budget_mib is not None:
        gpu_params["gpu_memory_budget"] = budget_mib << 20
    gpu = fb.train(gpu_params, x, label=y, weight=weight,
                   num_boost_round=4, quiet=True)

    cpu_path = tmp_path / f"cpu-{subsample}-{budget_mib}.json"
    gpu_path = tmp_path / f"gpu-{subsample}-{budget_mib}.json"
    cpu.save_model(str(cpu_path), quiet=True)
    gpu.save_model(str(gpu_path), quiet=True)
    assert gpu_path.read_bytes() == cpu_path.read_bytes()
    for opts in ({}, {"output_margin": True}, {"pred_leaf": True}):
        expected = cpu.predict(x, device="cpu", **opts)
        actual = gpu.predict(x, device=adapter, **opts)
        assert (actual.dtype, actual.shape, actual.tobytes()) == (
            expected.dtype, expected.shape, expected.tobytes()
        ), opts


@pytest.mark.parametrize(
    ("objective", "case"),
    [
        ("binary:logistic", "packed"),
        ("binary:logitraw", "packed"),
        ("reg:logistic", "packed"),
        ("reg:logistic", "fractional"),
        ("binary:logistic", "weighted"),
        ("binary:logistic", "scale_pos_weight"),
    ],
)
def test_native_sampled_logistic_upload(adapter, tmp_path, capfd, monkeypatch,
                                        objective, case):
    """Check both upload formats against the same Vulkan fit with host quantization."""
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")
    monkeypatch.setenv("FB_VULKAN_LEAF", "0")
    n = 16_513  # One valid lane in the last quantization workgroup.
    rng = np.random.default_rng(104)
    x = rng.standard_normal((n, 8), dtype=np.float32)
    y = (x[:, 0] + x[:, 1] > x[:, 2]).astype(np.float32)
    x[::19, 2] = np.nan
    x[:, 7] = x[:, 0]
    # Exercise both signs, sigmoid saturation, very small probabilities and
    # the Hessian floor alongside ordinary margins that change each round.
    margin = rng.standard_normal(n, dtype=np.float32)
    margin[::29] = np.resize(
        np.array([-100, -88, -37, -17, -0.0, 0, 0.02, 16, 17, 88], np.float32),
        margin[::29].size,
    )
    params = dict(device=adapter, objective=objective, gpu_math="exact", max_depth=4,
                  max_bin=63, cols_per_block=8, seed=661, subsample=0.625,
                  colsample_bytree=0.75, nthread=2)
    fit = dict(label=y, base_margin=margin, num_boost_round=4, quiet=True)
    if case == "fractional":
        y[-1] = 0.25  # A single soft label in the tail disqualifies the whole fit.
    elif case == "weighted":
        fit["weight"] = rng.uniform(0.25, 2.0, size=n).astype(np.float32)
        fit["weight"][::43] = 0
    elif case == "scale_pos_weight":
        params["scale_pos_weight"] = 2.5

    monkeypatch.setenv("FB_VULKAN_QUANTIZE", "0")
    host = fb.train(params.copy(), x, **fit)
    assert "vk_profile device_quant" not in capfd.readouterr().err
    monkeypatch.setenv("FB_VULKAN_QUANTIZE", "1")
    device = fb.train(params.copy(), x, **fit)
    log = capfd.readouterr().err
    assert "sample_scale_mismatch" not in log and "root_record_failed" not in log, log
    # The backend reports the first tree. Reproduce its unsigned wrapping hash
    # independently. Count selected rows even when a weight or fixed pair is zero.
    z = np.arange(n, dtype=np.uint64) * np.uint64(0xD6E8FEB86659FD93)
    z ^= np.uint64(params["seed"])
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    selected = np.count_nonzero(((z ^ (z >> 31)) >> 11) < int(params["subsample"] * 2**53))
    packed = case == "packed"
    marker = (f"vk_profile device_quant rows={n} device_root=true readback_bytes=40 "
              f"sampled=true selected={selected} logistic={str(packed).lower()} "
              f"upload_bytes={n * (4 if packed else 8)}")
    assert [line for line in log.splitlines() if "vk_profile device_quant" in line] == [marker], log

    assert host.num_trees == device.num_trees == fit["num_boost_round"]
    for name, model in (("host", host), ("device", device)):
        model.save_model(str(tmp_path / f"{name}.json"), quiet=True)
    assert (tmp_path / "host.json").read_bytes() == (tmp_path / "device.json").read_bytes()
    # Predict every row, including all rows omitted from each training sample.
    for opts in ({}, {"output_margin": True}, {"pred_leaf": True}):
        expected = host.predict(x, device="cpu", **opts)
        actual = device.predict(x, device=adapter, **opts)
        assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype), opts
        assert actual.tobytes() == expected.tobytes(), opts


@pytest.mark.parametrize("cross_limit", [False, True])
def test_resident_training_margins(adapter, tmp_path, capfd, monkeypatch, cross_limit):
    """Predictions advance for every row, even on a sampled or declined tree."""
    n = 16_513
    rng = np.random.default_rng(105)
    x = rng.standard_normal((n, 8), dtype=np.float32)
    y = (x[:, 0] > 0).astype(np.float32)
    x[::17, 3] = np.nan
    base = rng.normal(0, 0.25, n).astype(np.float32)
    if cross_limit:
        # These negative rows cross the lookup boundary after one tree.
        base[(x[:, 0] < -1) & (np.arange(n) % 3 == 0)] = -15.999
    params = dict(objective="binary:logistic", gpu_math="exact",
                  max_depth=3, max_bin=63, cols_per_block=8, seed=105,
                  subsample=0.6, colsample_bytree=1.0, nthread=2)
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")
    monkeypatch.setenv("FB_VULKAN_LEAF", "0")
    monkeypatch.setenv("FB_VULKAN_QUANTIZE", "1")
    models = []
    for device, mode in (("cpu", "0"), (adapter, "0"), (adapter, "1")):
        monkeypatch.setenv("FB_VULKAN_RESIDENT_MARGINS", mode)
        model = fb.train(dict(params, device=device), x, label=y, base_margin=base.copy(),
                         num_boost_round=5, quiet=True)
        log = capfd.readouterr().err
        init = [line for line in log.splitlines() if "vk_profile margin_init " in line]
        if mode == "1":
            # Heterogeneous margins require both arrays to be written by the host.
            size = base.nbytes + y.nbytes
            assert init in (
                [f"vk_profile margin_init upload_bytes={size} fill_bytes=0 mapped_bytes=0"],
                [f"vk_profile margin_init upload_bytes=0 fill_bytes=0 mapped_bytes={size}"],
            ), log
            steps = 1 if cross_limit else 5
            recovery = n * 4 if cross_limit else 0
            # A declined next root needs the preceding update for recovery.
            updates = steps if cross_limit else steps - 1
            assert (f"resident_margins samples={steps} updates={updates} "
                    f"init_bytes={n * 8} recovery_bytes={recovery}") in log, log
        else:
            assert not init and "resident_margins samples=" not in log, log
        path = tmp_path / f"resident-{device.split(':')[0]}-{mode}.json"
        model.save_model(str(path), quiet=True)
        models.append((path.read_bytes(), model.predict(x, output_margin=True).tobytes()))
    assert models[0] == models[1] == models[2]



@pytest.mark.parametrize("max_bin", [127, 512])
def test_stream_partial_final_word(adapter, max_bin, tmp_path):
    # The last row occupies a partial word at both bin widths. Its large
    # weight makes dropping the last bin observable at split selection.
    x = np.arange(1025, dtype=np.float32).reshape(-1, 1)
    y = (x[:, 0] > 600).astype(np.float32)
    y[-1] = 0
    w = np.ones(len(y), dtype=np.float32)
    w[-1] = 64
    params = dict(objective="binary:logistic", max_depth=9, max_bin=max_bin,
                  cols_per_block=1, nthread=2, seed=661, gpu_math="exact")
    cpu = fb.train(params, x, label=y, weight=w, num_boost_round=2, quiet=True)
    gpu = fb.train(dict(params, device=adapter, gpu_memory_budget=256 << 20),
                   x, label=y, weight=w, num_boost_round=2, quiet=True)
    for tag, model in (("cpu", cpu), ("gpu", gpu)):
        model.save_model(str(tmp_path / f"{tag}.json"), quiet=True)
    assert (tmp_path / "cpu.json").read_bytes() == (tmp_path / "gpu.json").read_bytes()
    np.testing.assert_array_equal(cpu.predict(x), gpu.predict(x, device=adapter))


def test_dense_byte_blocks_resample_and_handle_missing(adapter, tmp_path):
    """Exercise multiple features per score group, including a tied cut."""
    rng = np.random.default_rng(191)
    x = rng.standard_normal((2052, 640), dtype=np.float32)
    # Two identical columns more than 512 positions apart compete across
    # score groups when sampled. A single column can change the dense proof.
    x[:, -1] = x[:, 0]
    x[:, 2] = np.rint(x[:, 2])
    x[::7, 1] = np.nan
    y = ((x[:, 0] > 0) ^ np.isnan(x[:, 1])).astype(np.float32)
    params = dict(objective="binary:logistic", gpu_math="exact", max_depth=4,
                  max_bin=255, cols_per_block=640, seed=191, subsample=0.7,
                  colsample_bytree=0.85, nthread=2)
    for missing in (True, False):
        if not missing:
            x[::7, 1] = -1
        outputs = []
        for device in ("cpu", adapter):
            model = fb.train(dict(params, device=device), x, label=y,
                             num_boost_round=6, quiet=True)
            path = tmp_path / f"tree-{len(outputs)}.json"
            model.save_model(str(path), quiet=True)
            outputs.append(path.read_bytes())
        assert outputs[0] == outputs[1], (adapter, missing)
