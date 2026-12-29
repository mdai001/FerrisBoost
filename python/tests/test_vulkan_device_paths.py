"""Small single-adapter exact fits outside the resident numeric frontier."""

import json
import re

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
    if not devices:
        pytest.skip("No Vulkan compute adapter")
    # Prefer physical GPUs, while allowing a separately configured software run.
    device = next((d for d in devices if d["type"] in (1, 2)), devices[0])
    return device["index"]


@pytest.fixture
def compare(adapter, tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")
    monkeypatch.setenv("FB_VULKAN_TRAIN_STATS", "1")
    selector = f"vulkan:{adapter}"

    def run(x, y, *, feature_types=None, **overrides):
        params = {
            "objective": "reg:squarederror", "gpu_math": "exact",
            "max_depth": 3, "max_bin": 31, "cols_per_block": 2,
            "base_score": 0.0, "eta": 1.0, "lambda": 0.0, "nthread": 1,
            "seed": 131, **overrides,
        }

        def fit(device, name):
            model = fb.train(dict(params, device=device), x, label=y,
                             feature_types=feature_types, num_boost_round=1, quiet=True)
            path = tmp_path / f"{name}.json"
            model.save_model(str(path), quiet=True)
            return model, path.read_bytes()

        cpu, expected = fit("cpu", "reference")
        capfd.readouterr()
        gpu, actual = fit(selector, "candidate")
        log = capfd.readouterr().err
        assert actual == expected
        assert re.search(r"vk_profile peak_bytes=[1-9]\d*", log), log
        # Basic reports pipeline selection, not dispatch counts or PCIe bytes.
        # Accept a device-level route too if the backend gains wider coverage.
        if not re.search(r"\blevel_submits=[1-9]", log):
            assert "vk_profile histogram=train_hist " in log, log

        for options in ({}, {"output_margin": True}, {"pred_leaf": True}):
            ref = cpu.predict(x, device="cpu", **options)
            got = gpu.predict(x, device=selector, **options)
            prediction_log = capfd.readouterr().err
            marker = f"VULKAN_PREDICT index={adapter} rows={len(x)}"
            assert marker in prediction_log.splitlines(), prediction_log
            assert (ref.dtype, ref.shape) == (got.dtype, got.shape)
            assert ref.tobytes() == got.tobytes(), options

        tree = json.loads(actual)["learner"]["gradient_booster"]["model"]["trees"][0]
        return tree, log

    return run


@pytest.mark.parametrize("onehot", [1, 8])
def test_categorical_missing_and_noncontiguous_codes(compare, onehot):
    codes = np.tile(np.array([0, 1, 2, 3, 4, 5, np.nan], dtype=np.float32), 32)
    x = np.column_stack((codes, np.repeat(np.arange(32, dtype=np.float32), 7)))
    y = np.isin(codes, [1, 3, 5]).astype(np.float32)
    tree, _ = compare(x, y, feature_types=["c", "q"], max_cat_to_onehot=onehot)
    assert tree["split_type"][0] == 1
    assert tree["categories_nodes"][0] == 0


def _bits():
    rows = np.tile(np.arange(8), 32)
    return ((rows[:, None] >> np.arange(3)) & 1).astype(np.float32)


@pytest.mark.parametrize("constraint", [
    {"monotone_constraints": [0, 1, 0]},
    {"interaction_constraints": [[0, 2], [1]]},
], ids=["monotone", "interaction"])
def test_constraints_exclude_stronger_second_split(compare, constraint):
    x = _bits()
    a, b, c = x.T
    # b would win after a. Its negative effect violates the increasing
    # constraint, and the alternative interaction groups isolate it from a.
    tree, _ = compare(x, 8 * a - 4 * b + 2 * c, **constraint)
    splits = [f for f, left in zip(tree["split_indices"], tree["left_children"]) if left >= 0]
    assert splits == [0, 2, 2]


def test_regularized_clipped_leaf_weights(compare):
    x = _bits()
    y = 8 * (2 * x[:, 0] - 1)
    tree, _ = compare(x, y, alpha=0.25, max_delta_step=0.75, max_depth=1)
    assert tree["split_indices"][0] == 0
    left, right = tree["left_children"][0], tree["right_children"][0]
    assert left >= 0 and right >= 0
    assert [tree["split_conditions"][i] for i in (left, right)] == [-0.75, 0.75]


def test_symmetric_joint_choice_across_blocks(compare):
    x = _bits()
    a, b, c = x.T
    # The children prefer different features. b wins the sum of gains.
    y = 16 * a + np.where(a == 0, 4 * b + c, b + 3 * c)
    tree, _ = compare(x, y, grow_policy="symmetric", max_depth=2)
    left, right = tree["left_children"][0], tree["right_children"][0]
    assert left >= 0 and right >= 0 and tree["split_indices"][0] == 0
    assert tree["split_indices"][left] == tree["split_indices"][right] == 1
    for field in ("split_conditions", "default_left"):
        assert tree[field][left] == tree[field][right]


@pytest.mark.parametrize("depth", [9, 10, 11])
def test_deep_numeric_frontier(compare, depth):
    # Exponential targets peel off one distinct value per level. A balanced
    # tree would stop too early or require thousands of tiny dispatches.
    values = np.repeat(np.arange(12, dtype=np.float32), 16)
    if depth == 10:
        values = np.append(values, np.float32(0))  # unaligned byte-column stride
    x = np.column_stack((values, values))
    tree, log = compare(x, np.exp2(2 * values), max_depth=depth,
                        gpu_memory_budget=64 << 20, device_quantize=False)
    frontier = [0]
    for _ in range(depth):
        frontier = [tree[key][i] for i in frontier if tree["left_children"][i] >= 0
                    for key in ("left_children", "right_children")]
        assert frontier, "the test tree stopped before reaching the requested depth"
    assert all(tree["left_children"][i] == -1 for i in frontier)

    # FP64, descriptor limits and scratch space govern streaming eligibility.
    # The public enumeration API does not expose those capabilities.
    if "vk_profile stream_tiles=" in log:
        assert re.search(r"\blevel_submits=[1-9]", log), log
        assert re.search(r"\bpartition_submits=[1-9]", log), log
        assert f"pairs_bytes={len(x) * 16} external_pairs=false" in log, log
        # Directly mapped columns need no staging submissions. The pair
        # allocation above is a logical size, not a measured transfer count.
        if len(x) % 4 or "mapped_columns=true" in log:
            assert " upload_submits=0 " in log, log


@pytest.mark.parametrize("missing, sampling", [
    pytest.param(False, 1.0, id="dense"),
    pytest.param(True, 1.0, id="missing"),
    pytest.param(False, 0.6, id="sampled"),
])
def test_host_pairs_reach_full_terminal_resident_frontier(compare, missing, sampling):
    depth = 6
    # Both the sampled reservation and direct root need >512 selected columns.
    features = 900 if sampling < 1 else 513
    # Each column starts with 192 byte bins. Uniform targets in groups of
    # three give balanced splits and leave three rows in every terminal leaf.
    values = np.arange(192, dtype=np.float32)
    x = np.repeat(values[:, None], features, axis=1)
    if missing:
        # Missing data rules out the paired scorer after root reservation.
        # The remaining identical columns still support a full tree.
        x[0, -1] = np.nan
    y = values // 3
    # Square error with no row sampling and device quantization disabled uses
    # host-supplied gradient pairs throughout the fit.
    tree, log = compare(x, y, max_depth=depth, max_bin=255, cols_per_block=features,
                        colsample_bytree=sampling, gpu_memory_budget=192 << 20,
                        device_quantize=False)

    # The compare fixture already checks byte-exact CPU model and prediction
    # parity. A full tree forces all 32 nodes at the last scoring level.
    assert int(tree["tree_param"]["num_nodes"]) == (1 << (depth + 1)) - 1
    levels = re.search(r"\blevel_submits=(\d+)\b", log)
    if levels is None or int(levels[1]) == 0:
        pytest.skip("Vulkan adapter did not select resident scoring")
    assert int(levels[1]) == depth, log
    assert re.search(r"vk_profile resident_blocks=1\b[^\n]*\bexternal_pairs=false\b", log), log
