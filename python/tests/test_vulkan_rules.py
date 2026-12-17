"""Set FB_TEST_VULKAN=1 on a physical GPU supporting resident FP64 scoring."""

import json
import os
import re

import numpy as np
import pytest

import ferrisboost as fb


pytestmark = pytest.mark.skipif(
    os.environ.get("FB_TEST_VULKAN") != "1", reason="requires explicit Vulkan test opt-in"
)


@pytest.fixture(scope="module")
def adapter():
    try:
        devices = fb.vulkan_devices()
    except RuntimeError as error:
        if str(error).startswith(("load Vulkan loader", "create Vulkan instance",
                                  "Vulkan 1.1 or newer is required")):
            pytest.skip("Vulkan loader or driver unavailable")
        raise
    for kind in (2, 1):
        for device in devices:
            if device["type"] == kind:
                return f"vulkan:{device['index']}"
    pytest.skip("No discrete or integrated Vulkan GPU")


@pytest.fixture
def compare(adapter, tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")

    def run(x, y, *, types=None, fallback=False, **options):
        params = {
            "objective": "reg:squarederror", "gpu_math": "exact", "device_quantize": False,
            "max_depth": 2, "max_bin": 64, "cols_per_block": x.shape[1], "nthread": 1,
            "base_score": 0.0, "eta": 1.0, "lambda": 0.0, "seed": 131, **options,
        }

        def fit(device, name):
            model = fb.train(dict(params, device=device), x, label=y, feature_types=types,
                             num_boost_round=1, quiet=True)
            path = tmp_path / f"{name}.json"
            model.save_model(str(path), quiet=True)
            return model, path.read_bytes()

        cpu, expected = fit("cpu", "cpu")
        capfd.readouterr()
        gpu, actual = fit(adapter, "gpu")
        log = capfd.readouterr().err
        assert actual == expected
        # This marker follows submission and winner readback, not pipeline creation.
        if fallback:
            assert "vk_profile special_score " not in log, log
            assert re.search(r"vk_profile peak_bytes=[1-9]", log), log
        else:
            joint = "true" if params.get("grow_policy") == "symmetric" else "false"
            for depth in range(params["max_depth"]):
                nodes = 1 << depth
                pattern = (rf"^vk_profile special_score nodes={nodes} features=(\d+) "
                           rf"symmetric={joint} depth={depth} readback_bytes={64 * nodes}$")
                # Device planning may split a wide category group across blocks.
                assert sum(map(int, re.findall(pattern, log, re.M))) == x.shape[1], log
        for kw in ({}, {"output_margin": True}, {"pred_leaf": True}):
            ref = cpu.predict(x, device="cpu", **kw)
            got = gpu.predict(x, device=adapter, **kw)
            assert (got.dtype, got.shape, got.tobytes()) == (ref.dtype, ref.shape, ref.tobytes())
        return json.loads(expected)["learner"]["gradient_booster"]["model"]["trees"][0]

    return run


@pytest.mark.parametrize("joint", [False, True], ids=["depthwise", "symmetric"])
def test_categorical_missing_direction_and_feature_tie(compare, joint):
    # Children prefer opposite missing routes. The stronger second child wins jointly.
    side = np.repeat([0, 1], 5)
    cat = np.tile([0, 1, 2, 3, np.nan], 2)
    x = np.tile(np.column_stack((side, cat, cat)), (32, 1)).astype("f")
    y = np.tile([-24, -16, -24, -16, -24, 12, 28, 12, 28, 28], 32).astype("f")
    options = {"grow_policy": "symmetric"} if joint else {}
    tree = compare(x, y, types=["q", "c", "c"], max_cat_to_onehot=1, **options)
    left, right = tree["left_children"][0], tree["right_children"][0]
    assert [tree["split_indices"][i] for i in (0, left, right)] == [0, 1, 1]
    assert sorted(tree["categories_nodes"]) == sorted([left, right])
    assert tree["categories_sizes"] == [2, 2]
    assert tree["categories"] == [0, 2, 0, 2]
    assert [bool(tree["default_left"][i]) for i in (left, right)] == [joint, True]


def test_monotone_and_interaction_masks(compare):
    # The reversed root violates monotonicity. Below a, b is stronger but
    # excluded by the interaction mask. The first copy of c must win the tie.
    a, b, c = ((np.tile(np.arange(8), 32)[:, None] >> np.arange(3)) & 1).astype("f").T
    x = np.column_stack((1 - a, a, b, c, c))
    tree = compare(x, 8 * a - 4 * b + 2 * c, monotone_constraints=[1, 1, 0, 0, 0],
                   interaction_constraints=[[0, 1, 3, 4], [2]])
    assert [f for f, child in zip(tree["split_indices"], tree["left_children"])
            if child >= 0] == [1, 3, 3]


@pytest.mark.parametrize("width", [256, 257])
def test_category_packet_boundary(compare, width):
    code = np.tile(np.arange(width, dtype="f"), 8)
    x = np.column_stack((code, code))
    # The final bit fits at 256 categories. One more category needs exact fallback.
    mask = [0, 31, 32, width - 1]
    tree = compare(x, (~np.isin(code, mask)).astype("f"), types=["c", "c"],
                   max_cat_to_onehot=1, max_depth=1, fallback=width > 256)
    assert tree["split_indices"][0] == 0
    assert tree["categories"] == mask


@pytest.mark.parametrize("joint", [False, True], ids=["monotone", "symmetric"])
def test_wide_tie_and_last_cut_across_groups(compare, joint):
    # Feature 512 shares a workgroup with 0. When 511 ties 512, choosing
    # the lower workgroup ID would incorrectly select 512.
    n = 320
    side = np.repeat(np.arange(2, dtype="f"), n + 1)
    rank = np.tile(np.arange(n + 1), 2)
    signal = np.tile(np.append(np.arange(n, dtype="f"), np.float32(np.nan)), 2)
    filler = ((rank + n // 2) % n).astype("f")
    x = np.repeat(filler[:, None], 514, axis=1)
    winner = 511 if joint else 0
    x[:, winner] = x[:, 512] = signal
    x[:, 513] = side * (n // 2) + rank % (n // 2)
    y = (8 * side + ((signal == n - 1) | np.isnan(signal))).astype("f")
    policy = {"grow_policy": "symmetric"} if joint else {"monotone_constraints": [1] * 514}
    tree = compare(x, y, max_bin=n + 1, cols_per_block=1028, **policy)
    assert tree["split_indices"][0] == 513
    for child in (tree["left_children"][0], tree["right_children"][0]):
        assert child >= 0
        assert tree["split_indices"][child] == winner
        assert tree["split_conditions"][child] == n - 1.5
        assert not tree["default_left"][child]
