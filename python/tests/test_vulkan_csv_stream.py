"""Vulkan must size CSV column blocks from the first pass over all files."""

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


# narrow_block_width reserves a quarter of 32 MiB for a block. At depth 8,
# 16 * (255 * 128 * 16 + 2048) exactly fills that allowance. One more row
# forces two balanced blocks. Neither gzip shard alone crosses the boundary.
@pytest.mark.parametrize(
    "suffix, sizes, width, expected_blocks",
    [
        (".csv", (2048,), None, 1),
        (".csv", (2049,), None, 2),
        (".csv.gz", (1024, 1025), None, 2),
        (".csv.gz", (1024, 1025), 3, 6),
    ],
)
def test_csv_block_width_after_first_pass(
    tmp_path, adapter, monkeypatch, capfd, suffix, sizes, width, expected_blocks
):
    rows = sum(sizes)
    x = np.random.default_rng(146).integers(0, 8, size=(rows, 16)).astype(np.float32)
    y = x[:, 0] + 2 * x[:, -1]
    table = np.column_stack((x, y))
    header = ",".join(f"f{i}" for i in range(16)) + ",target"
    paths = []
    start = 0
    for i, size in enumerate(sizes):
        path = str(tmp_path / f"part-{i}{suffix}")
        # NumPy compresses .gz paths automatically.
        np.savetxt(
            path, table[start : start + size], fmt="%d", delimiter=",", header=header, comments=""
        )
        paths.append(path)
        start += size
    source = paths[0] if len(paths) == 1 else paths

    params = dict(
        objective="reg:squarederror", gpu_math="exact", max_bin=255, max_depth=8,
        nthread=1, ingest_threads=1, seed=146,
    )
    cpu = fb.train(
        dict(params, device="cpu"), source, label="target", num_boost_round=2, quiet=True
    )
    params.update(device=adapter, device_quantize=True, gpu_memory_budget=32 << 20)
    if width is not None:
        params["cols_per_block"] = width
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")
    capfd.readouterr()
    gpu = fb.train(params, source, label="target", num_boost_round=2, quiet=False)
    log = capfd.readouterr().err
    assert f"SETUP input=csv files={len(paths)} rows={rows} features=16 " in log, log
    assert f"vk_profile device_quant rows={rows} " in log, log
    # All features participate and the eight-bin histograms fit on the device.
    # Each resident block therefore corresponds to one physical column block.
    assert "vk_profile stream_tiles=" not in log, log
    blocks = re.findall(r"vk_profile resident_blocks=(\d+) ", log)
    assert blocks == [str(expected_blocks)], log

    expected, actual = tmp_path / "cpu.json", tmp_path / "vulkan.json"
    cpu.save_model(str(expected), quiet=True)
    gpu.save_model(str(actual), quiet=True)
    assert actual.read_bytes() == expected.read_bytes()
    for options in ({}, {"output_margin": True}, {"pred_leaf": True}):
        ref = cpu.predict(x, device="cpu", **options)
        got = gpu.predict(x, device=adapter, **options)
        assert (got.dtype, got.shape) == (ref.dtype, ref.shape)
        assert got.tobytes() == ref.tobytes(), options
