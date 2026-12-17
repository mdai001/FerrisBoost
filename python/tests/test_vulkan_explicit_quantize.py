"""Public exact quantization policy on native Vulkan adapters."""

import os
import re

import numpy as np
import pytest

import ferrisboost as fb


def _vulkan_devices():
    try:
        return fb.vulkan_devices()
    except RuntimeError as error:
        if str(error).startswith(
            ("load Vulkan loader", "create Vulkan instance", "Vulkan 1.1 or newer is required")
        ):
            pytest.skip("Vulkan loader or driver unavailable")
        raise


@pytest.fixture(scope="module")
def adapter():
    if "FB_TEST_VULKAN_DEVICE" in os.environ:
        return os.environ["FB_TEST_VULKAN_DEVICE"]
    devices = _vulkan_devices()
    if not devices:
        pytest.skip("No Vulkan adapter")
    # Also exercise software Vulkan when it is the only available device.
    device = next((d for d in devices if d["type"] in (1, 2)), devices[0])
    return f"vulkan:{device['index']}"


def data(n):
    x = np.random.default_rng(661).standard_normal((n, 6), dtype=np.float32)
    y = (x[:, 0] + x[:, 1] > x[:, 2]).astype(np.float32)
    x[::17, 1] = np.nan
    x[:, -1] = x[:, 0]
    return x, y


@pytest.mark.parametrize("device", ["vulkan", "vulkan:0"])
def test_vulkan_rejects_fast_before_device_creation(device):
    x, y = data(16)
    with pytest.raises(ValueError) as exc:
        fb.train(dict(device=device, gpu_math="fast"), x, label=y, num_boost_round=1, quiet=True)
    assert str(exc.value) == "Vulkan supports only gpu_math='exact'. Use CUDA for gpu_math='fast'"


@pytest.mark.parametrize("rows,rate", [(513, 1.0), (16419, 0.625)])
def test_explicit_quantization_exact(adapter, rows, rate, tmp_path, monkeypatch, capfd):
    x, y = data(rows)
    params = dict(
        objective="binary:logistic",
        gpu_math="exact",
        max_depth=4,
        max_bin=63,
        seed=661,
        subsample=rate,
        colsample_bytree=0.75,
        nthread=2,
    )
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")

    def fit(device, **options):
        model = fb.train(
            dict(params, device=device, **options), x, label=y, num_boost_round=3, quiet=True
        )
        log = capfd.readouterr().err
        path = tmp_path / "model.json"
        model.save_model(str(path), quiet=True)
        margins = model.predict(x, device="cpu", output_margin=True)
        return (path.read_bytes(), margins.tobytes()), log

    expected, _ = fit("cpu")
    marker = f"vk_profile device_quant rows={rows} "
    monkeypatch.delenv("FB_VULKAN_QUANTIZE", raising=False)
    automatic, log = fit(adapter)
    assert automatic == expected
    if rows == 513:
        assert marker not in log

    # Explicit policy wins in both directions, including below the dispatch
    # threshold where forcing the bitmap quantizer is the only device route.
    monkeypatch.setenv("FB_VULKAN_QUANTIZE", "1")
    host, log = fit(adapter, device_quantize=False)
    assert host == expected
    assert marker not in log
    monkeypatch.setenv("FB_VULKAN_QUANTIZE", "0")
    explicit, log = fit(adapter, device_quantize=True)
    assert explicit == expected
    assert marker in log, log
    if rows == 513:
        assert marker + "bitmap_bytes=72" in log, log


@pytest.mark.parametrize(
    "overrides,reason",
    [
        (dict(gpu_memory_budget=4096), "gpu_memory_budget"),
    ],
)
def test_explicit_quantization_cannot_silently_use_host(adapter, overrides, reason):
    x, y = data(513)
    params = dict(
        device=adapter,
        objective="binary:logistic",
        gpu_math="exact",
        device_quantize=True,
        max_depth=4,
        max_bin=63,
        nthread=2,
    )
    params.update(overrides)
    with pytest.raises((ValueError, RuntimeError), match=rf"device_quantize=True.*{reason}"):
        fb.train(params, x, label=y, num_boost_round=1, quiet=True)


@pytest.mark.parametrize(
    "depth,objective,extra",
    [
        (0, "reg:squarederror", {}),
        (0, "multi:softprob", {"num_class": 3}),
        (9, "reg:squarederror", {}),
        (10, "reg:squarederror", {}),
        (11, "reg:squarederror", {}),
        (14, "reg:squarederror", {}),
        (4, "multi:softprob", {"num_class": 3}),
        (4, "reg:quantileerror", {"quantile_alpha": [0.2, 0.7]}),
    ],
)
def test_explicit_deep_and_output_quantization(
    adapter, depth, objective, extra, tmp_path, monkeypatch, capfd
):
    x, y = data(4097)
    if depth > 8:
        y = np.arange(len(x), dtype="f") % 31
    if "num_class" in extra:
        y = np.arange(len(x), dtype="f") % 3
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")

    def fit(device, **kwargs):
        p = dict(
            device=device,
            gpu_math="exact",
            objective=objective,
            max_depth=depth,
            max_bin=31,
            nthread=2,
            seed=311,
            subsample=0.75,
            **extra,
            **kwargs,
        )
        model = fb.train(p, x, label=y, num_boost_round=3, quiet=True)
        log = capfd.readouterr().err
        if device == adapter:
            assert "vk_profile device_quant" in log
        path = tmp_path / "explicit.json"
        model.save_model(str(path), quiet=True)
        return path.read_bytes()

    assert fit(adapter, device_quantize=True) == fit("cpu")


def test_full_sample_resident_unit_weights(adapter, tmp_path, monkeypatch, capfd):
    # An odd stride exercises the tail workgroup and mapped column cache.
    x, y = data(16513)
    weights = np.ones(len(y), dtype=np.float32)
    base = np.full_like(y, -0.375)  # A zero-fill would change the first tree.
    params = dict(objective="binary:logistic", gpu_math="exact", max_depth=3,
                  max_bin=63, cols_per_block=8, subsample=1.0, seed=134, nthread=2)
    monkeypatch.setenv("FB_VULKAN_RESIDENT_MARGINS", "1")
    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")
    monkeypatch.setenv("FB_VULKAN_LEAF", "0")

    def fit(device, **options):
        model = fb.train(dict(params, device=device, **options), x, label=y,
                         weight=weights, base_margin=base.copy(), num_boost_round=4, quiet=True)
        log = capfd.readouterr().err
        path = tmp_path / "model.json"
        model.save_model(str(path), quiet=True)
        return (path.read_bytes(), model.predict(x, device="cpu").tobytes()), log

    expected, _ = fit("cpu")
    actual, log = fit(adapter, device_quantize=True)
    assert actual == expected
    init = [line for line in log.splitlines() if "vk_profile margin_init " in line]
    assert init in (
        [f"vk_profile margin_init upload_bytes={y.nbytes} fill_bytes={base.nbytes} mapped_bytes=0"],
        [f"vk_profile margin_init upload_bytes=0 fill_bytes=0 mapped_bytes={base.nbytes + y.nbytes}"],
    ), log
    assert "resident_margins samples=4 updates=3" in log, log
    assert "exact_io input_bytes=0 root_bytes=160 delta_bytes=0" in log, log


# Probe the public capability checks without building a tree. The same 4 KiB
# budget as the single-adapter rejection test cannot hold even the fixed pairs.
_MULTI_ROWS = 2053
_UNSUPPORTED = (
    r"device_quantize=True.*Vulkan quantization "
    r"(?:requires (?:shaderFloat64|\d+ compute threads|\d+ storage buffer bindings)"
    r"|cannot dispatch \d+ rows|needs a \d+-byte buffer)"
)


def _quantization_rejection(selector):
    x, y = data(_MULTI_ROWS)
    params = dict(device=selector, device_quantize=True, gpu_math="exact",
                  objective="binary:logistic", max_depth=3, max_bin=31,
                  cols_per_block=2, gpu_memory_budget=4096, nthread=2)
    with pytest.raises((ValueError, RuntimeError)) as exc:
        fb.train(params, x, label=y, num_boost_round=1, quiet=True)
    return str(exc.value)


@pytest.fixture(scope="module")
def physical_adapters():
    # Vulkan integrated and discrete GPUs only. Never repeat an index or
    # substitute a CPU, virtual adapter or a synthetic second selector.
    indices = sorted({d["index"] for d in _vulkan_devices() if d["type"] in (1, 2)})
    if len(indices) < 2:
        pytest.skip("Two physical Vulkan GPUs required")
    capable, unsupported = [], []
    for index in indices:
        reason = _quantization_rejection(f"vulkan:{index}")
        if re.search(_UNSUPPORTED, reason):
            unsupported.append(index)
        else:
            assert re.search(r"device_quantize=True.*gpu_memory_budget", reason), reason
            capable.append(index)
    return capable, unsupported


def test_multi_quantization_checks_every_device(physical_adapters):
    capable, unsupported = physical_adapters
    if not unsupported:
        pytest.skip("No physical Vulkan GPU lacking quantization support")
    bad = unsupported[0]
    other = capable[0] if capable else unsupported[1]
    # In particular a capable first device must not hide an incapable second.
    for a, b in ((other, bad), (bad, other)):
        reason = _quantization_rejection(f"vulkan:{a},{b}")
        assert re.search(_UNSUPPORTED, reason), reason
        failed = re.search(r"device_quantize=True on vulkan:(\d+)", reason)
        assert failed and int(failed[1]) in set(unsupported) & {a, b}, reason


@pytest.mark.parametrize("source", ["constrained", "parquet"])
def test_multi_quantization_exact(physical_adapters, source, tmp_path, monkeypatch, capfd):
    capable, _ = physical_adapters
    if len(capable) < 2:
        pytest.skip("Two physical Vulkan GPUs supporting explicit quantization required")
    selector = f"vulkan:{capable[0]},{capable[1]}"
    x, y = data(_MULTI_ROWS)
    params = dict(objective="binary:logistic", gpu_math="exact", max_depth=3,
                  max_bin=31, cols_per_block=2, subsample=0.625, colsample_bytree=0.875,
                  seed=661, nthread=2)
    if source == "parquet":
        pa = pytest.importorskip("pyarrow")
        pq = pytest.importorskip("pyarrow.parquet")
        path = tmp_path / "blocks.parquet"
        pq.write_table(pa.table({**{f"f{i}": col for i, col in enumerate(x.T)}, "y": y}), path)
        train, label = str(path), "y"
        # Force the three column blocks through the disk-backed source.
        params.update(cache_budget_bytes=0, ingest_threads=1)
    else:
        train, label = x, y
        params["monotone_constraints"] = [1, 0, -1, 0, 0, 1]

    monkeypatch.setenv("FB_VULKAN_PROFILE", "1")

    def fit(device, **options):
        capfd.readouterr()
        model = fb.train(dict(params, device=device, **options), train, label=label,
                         num_boost_round=3, quiet=False)
        log = capfd.readouterr().err
        if device == selector:
            peaks = re.findall(r"vk_profile peak_bytes=(\d+)", log)
            assert len(peaks) == 2 and all(int(n) > 0 for n in peaks), log
            if options["device_quantize"]:
                # Workers can report in either order. Both must quantize.
                quantized = re.findall(
                    rf"vk_profile device_quant rows={len(x)} bitmap_bytes=\d+ adapter=(\d+)",
                    log,
                )
                assert set(map(int, quantized)) == set(capable[:2]), log
                assert "fallback=host" not in log, log
            else:
                assert "vk_profile device_quant " not in log, log
            if source == "parquet":
                reads = re.search(r"TRAIN_SOURCE block_reads=(\d+)", log)
                assert reads and int(reads[1]) >= 3, log
                assert re.search(r"TRAIN_SOURCE quantized_bytes_read=[1-9]", log), log
        out = tmp_path / "model.json"
        model.save_model(str(out), quiet=True)
        return model, out.read_bytes()

    cpu, expected = fit("cpu")
    outputs = ({}, {"output_margin": True}, {"pred_leaf": True})
    reference = [cpu.predict(x, device="cpu", **flags) for flags in outputs]
    assert np.isfinite(reference[1]).all() and np.ptp(reference[1]) > 0
    for explicit in (False, True):
        # The public policy must win even when the heuristic says the opposite.
        monkeypatch.setenv("FB_VULKAN_QUANTIZE", "0" if explicit else "1")
        model, encoded = fit(selector, device_quantize=explicit, gpu_memory_budget=32 << 20)
        assert encoded == expected, explicit
        for flags, ref in zip(outputs, reference):
            got = model.predict(x, device=selector, **flags)
            assert (got.shape, got.dtype) == (ref.shape, ref.dtype)
            assert got.tobytes() == ref.tobytes(), (explicit, flags)
