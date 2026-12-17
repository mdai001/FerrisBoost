"""Multi-file Parquet spill through tiled and Basic Vulkan Exact histograms."""

import hashlib
import json
import os
import re

import numpy as np
import pytest

import ferrisboost as fb

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

ROWS, COLS = 2053, 32
ROUNDS = 3
GPU_BUDGET = 16 << 20
PARAMS = dict(
    objective="reg:squarederror", gpu_math="exact", base_score=0.0,
    max_depth=8, max_bin=513, cols_per_block=16, colsample_bytree=0.625,
    subsample=0.75, eta=0.25, seed=146, nthread=1, ingest_threads=1,
)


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


def write_shards(directory):
    rng = np.random.default_rng(146)
    # Populate every wide bin. Spread signal across the four physical blocks.
    x = np.column_stack([rng.permutation(ROWS) % 513 for _ in range(COLS)]).astype("f")
    y = x[:, ::4].sum(axis=1) - x[:, 3::4].sum(axis=1)
    x[::23, 7::8] = np.nan
    table = pa.table({**{f"f{i}": x[:, i] for i in range(COLS)}, "target": y})
    paths = []
    for i, (start, end) in enumerate(((0, 511), (511, 1333), (1333, ROWS))):
        shard = table.slice(start, end - start)
        if i == 1:
            shard = shard.select(list(reversed(shard.column_names)))
        path = directory / f"part-{i}.parquet"
        pq.write_table(shard, str(path), row_group_size=257)
        paths.append(str(path))
    return paths, x


def cache_snapshot(cache):
    # Include timestamps so a rebuild with identical output is detectable.
    return {
        p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest())
        for p in cache.iterdir() if p.is_file()
    }


def check_disk_cache(cache, log):
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["source_files"]) == 3
    assert (manifest["n_rows"], manifest["n_features"]) == (ROWS, COLS)
    # The block width setting is in byte columns. Each u16 column uses two.
    assert manifest["block_widths"] == [2] * 4
    assert [len(group) for group in manifest["groups"]] == [8] * 4
    block_bytes = ROWS * 8 * 2
    for i in range(4):
        assert (cache / f"block-{i}.bin").stat().st_size == block_bytes

    # Even the smallest possible sample cannot hold a full resident frontier.
    selected = int(COLS * PARAMS["colsample_bytree"])
    bins = sorted(np.diff(manifest["cuts_offsets"]))
    frontier = 1 << (PARAMS["max_depth"] - 1)
    assert sum(bins[:selected]) * frontier * 16 > GPU_BUDGET

    # Only disk sources count quantized bytes. First touch verifies a full
    # block checksum, then compact reads should cost less than full blocks.
    (reads,) = re.findall(r"TRAIN_SOURCE block_reads=(\d+)", log)
    (size,) = re.findall(r"TRAIN_SOURCE quantized_bytes_read=(\d+)", log)
    assert ROUNDS * selected * ROWS * 2 <= int(size) < int(reads) * block_bytes, log


@pytest.mark.parametrize("policy", ["depthwise", "lossguide"])
def test_parquet_spill_to_vulkan_exact(tmp_path, adapter, monkeypatch, capfd, policy):
    paths, x = write_shards(tmp_path)
    cache = tmp_path / "quantized"
    params = dict(PARAMS, grow_policy=policy)
    if policy == "lossguide":
        params.update(max_leaves=6, alpha=0.25)

    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")
    monkeypatch.setenv("FB_VULKAN_QUANTIZE", "0")

    def fit(device, **options):
        capfd.readouterr()
        model = fb.train(
            dict(params, device=device, **options), paths, label="target",
            num_boost_round=ROUNDS, quiet=False,
        )
        log = capfd.readouterr().err
        assert f"SETUP input=parquet files=3 rows={ROWS} features={COLS} " in log, log
        assert f"TRAIN backend={device} trees={ROUNDS} " in log, log
        out = tmp_path / "model.json"
        model.save_model(str(out), quiet=True)
        return model, out.read_bytes(), log

    # Use the same file order and schema, with all quantized columns in RAM.
    cpu, expected, log = fit("cpu", cache_budget_bytes=2 << 20)
    assert "TRAIN_SOURCE quantized_bytes_read=0" in log.splitlines(), log
    assert not cache.exists()
    options = ({}, {"output_margin": True}, {"pred_leaf": True})
    reference = [cpu.predict(x, device="cpu", **kw) for kw in options]
    assert np.isfinite(reference[1]).all() and np.ptp(reference[1]) > 0

    snapshot = None
    for phase in ("cold", "warm"):
        model, encoded, log = fit(
            adapter, device_quantize=True, gpu_memory_budget=GPU_BUDGET,
            cache_budget_bytes=0, cache_path=str(cache),
        )
        assert encoded == expected, phase
        check_disk_cache(cache, log)
        if phase == "cold":
            snapshot = cache_snapshot(cache)
        else:
            assert cache_snapshot(cache) == snapshot, "warm fit rewrote the disk cache"

        assert f"vk_profile device_quant rows={ROWS} " in log, log
        assert "fallback=host" not in log, log
        peaks = re.findall(r"vk_profile peak_bytes=(\d+)", log)
        assert peaks and 0 < max(map(int, peaks)) <= GPU_BUDGET, log
        if policy == "depthwise":
            tiles = re.findall(r"vk_profile stream_tiles=(\d+) ", log)
            assert tiles and min(map(int, tiles)) >= 3, log
            assert "external_pairs=true" in log, log
            assert re.search(r"\blevel_submits=[1-9]", log), log
        else:
            # Loss-guided growth builds its selected blocks through Basic.
            # train_hist identifies the pipeline, not a dispatch count.
            assert "vk_profile histogram=train_hist " in log, log
            assert "vk_profile stream_tiles=" not in log, log
            assert "vk_profile special_score " not in log, log

        for kw, ref in zip(options, reference):
            actual = model.predict(x, device=adapter, **kw)
            assert (actual.dtype, actual.shape) == (ref.dtype, ref.shape)
            assert actual.tobytes() == ref.tobytes(), (phase, kw)


@pytest.mark.parametrize("rows", [4096, 4097])
def test_transient_byte_columns_are_replaced_each_round(adapter, tmp_path, monkeypatch, capfd, rows):
    # The shape and bin counts stay constant while the meaning of each
    # compact slot changes. Stale presence bits silently change this model.
    rng = np.random.default_rng(160)
    x = rng.integers(0, 8, (rows, 48)).astype("f")
    y = x[:, 0] * 3 + x[:, -1] - 2 * x[:, 26]
    path = tmp_path / "compact.parquet"
    pq.write_table(pa.table({**{f"f{i}": col for i, col in enumerate(x.T)}, "y": y}), path)
    p = dict(objective="reg:squarederror", max_depth=4, max_bin=31,
             colsample_bytree=0.5, seed=16, cols_per_block=48, nthread=2)
    ref = fb.train(dict(p, device="cpu"), str(path), label="y", num_boost_round=8, quiet=True)
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")
    capfd.readouterr()
    got = fb.train(dict(p, device=adapter, device_quantize=True, cache_budget_bytes=0,
                        cache_path=str(tmp_path / "cached"), gpu_memory_budget=32 << 20),
                   str(path), label="y", num_boost_round=8, quiet=True)
    log = capfd.readouterr().err
    assert "vk_profile device_quant" in log
    for name, model in [("ref", ref), ("gpu", got)]:
        model.save_model(str(tmp_path / f"{name}.json"), quiet=True)
    assert (tmp_path / "ref.json").read_bytes() == (tmp_path / "gpu.json").read_bytes()
    assert got.predict(x, device=adapter).tobytes() == ref.predict(x, device="cpu").tobytes()
