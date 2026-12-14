"""API 表面:参数解析、early stopping、evals_result、模型互通、错误处理。"""
import csv as csv_module
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import ferrisboost as fb

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"


def test_import_without_python_vulkan_bindings():
    # Exercise the public wrapper without loading a system driver or probing GPUs.
    code = """
import sys
sys.path.insert(0, sys.argv[1])
sys.modules["vulkan"] = None
sys.modules["ferrisboost._vulkan"] = None

import ferrisboost as fb

assert callable(fb._core._vulkan_devices)
devices = [{"index": 0}]
fb._core._vulkan_devices = lambda: devices
assert fb.vulkan_devices() == devices
"""
    # -I ignores PYTHONPATH, so pass the package location used by this test process.
    package_root = Path(fb.__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(package_root)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def toy(n=300, m=5, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 8, size=(n, m)).astype(np.float32)
    y = (x[:, 0] - x[:, 1] + rng.normal(0, 0.5, n) > 0).astype(np.float32)
    return x, y


BASE = {"objective": "binary:logistic", "max_depth": 3, "eta": 0.3, "nthread": 1}


# ---------------------------------------------------------------- 参数
def test_unknown_param_raises():
    x, y = toy()
    with pytest.raises(ValueError, match="unknown parameter"):
        fb.train({**BASE, "max_dpeth": 3}, x, label=y, num_boost_round=2)


def test_aliases_are_accepted():
    x, y = toy()
    a = fb.train({**BASE, "eta": 0.1, "lambda": 2.0}, x, label=y, num_boost_round=3)
    b = fb.train({"objective": "binary:logistic", "max_depth": 3, "nthread": 1,
                  "learning_rate": 0.1, "reg_lambda": 2.0},
                 x, label=y, num_boost_round=3)
    assert a.predict(x).tobytes() == b.predict(x).tobytes(), "别名和本名结果应该一样"


def test_unimplemented_param_is_explicit():
    x, y = toy()
    with pytest.raises(ValueError, match="random forest mode"):
        fb.train({**BASE, "num_parallel_tree": 8}, x, label=y, num_boost_round=2)


def test_bad_objective_lists_the_supported_ones():
    x, y = toy()
    with pytest.raises(ValueError) as e:
        fb.train({**BASE, "objective": "survival:bogus"}, x, label=y, num_boost_round=2)
    assert "binary:logistic" in str(e.value)


def test_max_bin_over_65535_rejected():
    x, y = toy()
    for bad in (0, 65536):
        with pytest.raises(ValueError, match="max_bin"):
            fb.train({**BASE, "max_bin": bad}, x, label=y, num_boost_round=2)


# ---------------------------------------------------------------- 训练控制
def test_early_stopping_and_evals_result():
    x, y = toy()
    xv, yv = toy(n=120, seed=1)
    result = {}
    model = fb.train(BASE, x, label=y, num_boost_round=100,
                     evals=[(xv, yv, "valid")], early_stopping_rounds=3,
                     evals_result=result)

    assert model.best_iteration is not None
    assert model.num_trees == model.best_iteration + 1 + 3, "耐心数错了"
    assert model.num_trees < 100, "早停没生效"
    assert list(result) == ["valid"]
    assert list(result["valid"]) == ["logloss"]
    assert len(result["valid"]["logloss"]) == model.num_trees
    assert result["valid"]["logloss"][model.best_iteration] == pytest.approx(
        model.best_score, rel=1e-6)


def test_callbacks_can_stop_training():
    x, y = toy()
    seen = []

    def stop_at_four(round_idx, metrics):
        seen.append(round_idx)
        return round_idx < 3          # 返回 False 就停

    model = fb.train(BASE, x, label=y, num_boost_round=50, callbacks=[stop_at_four])
    assert seen == [0, 1, 2, 3]
    assert model.num_trees == 4


def test_callback_exception_propagates():
    x, y = toy()

    def boom(round_idx, metrics):
        raise KeyError("回调炸了")

    with pytest.raises(KeyError, match="回调炸了"):
        fb.train(BASE, x, label=y, num_boost_round=5, callbacks=[boom])


def test_callback_sees_metrics():
    x, y = toy()
    xv, yv = toy(n=100, seed=2)
    seen = {}

    def watch(round_idx, metrics):
        seen.update(metrics)
        return True

    fb.train(BASE, x, label=y, num_boost_round=3,
             evals=[(xv, yv, "valid")], callbacks=[watch])
    assert "valid" in seen and "logloss" in seen["valid"]


def test_verbose_eval_prints(capfd):
    x, y = toy()
    xv, yv = toy(n=100, seed=3)
    fb.train(BASE, x, label=y, num_boost_round=4,
             evals=[(xv, yv, "valid")], verbose_eval=2)
    out = capfd.readouterr().out
    assert "valid-logloss" in out


def test_normal_runtime_summary_and_quiet_mode(capfd):
    x, y = toy(n=80)
    fb.train(BASE, x, label=y, num_boost_round=1)
    normal = capfd.readouterr()
    assert "CPU_THREADS" in normal.err
    assert "SETUP" in normal.err and "TRAIN" in normal.err and "END_TO_END" in normal.err

    fb.train(BASE, x, label=y, num_boost_round=1, quiet=True)
    quiet = capfd.readouterr()
    assert quiet.out == ""
    assert quiet.err == ""


# ---------------------------------------------------------------- 模型互通
def test_save_load_round_trip(tmp_path):
    x, y = toy()
    model = fb.train(BASE, x, label=y, num_boost_round=5)
    serial_path = tmp_path / "serial.json"
    parallel_path = tmp_path / "parallel.json"
    model.save_model(str(serial_path), model_io_threads=1)
    model.save_model(str(parallel_path), model_io_threads=4)
    assert parallel_path.read_bytes() == serial_path.read_bytes()

    serial = fb.Model.load_model(str(serial_path), model_io_threads=1)
    parallel = fb.Model.load_model(str(serial_path), model_io_threads=4)
    expected = model.predict(x, output_margin=True).tobytes()
    assert serial.num_trees == parallel.num_trees == model.num_trees
    assert serial.predict(x, output_margin=True).tobytes() == expected
    assert parallel.predict(x, output_margin=True).tobytes() == expected


def test_save_model_overwrites_existing_model_without_leaking_temp_files(tmp_path):
    x, y = toy(seed=10)
    x_new, y_new = toy(seed=11)
    old_model = fb.train(BASE, x, label=y, num_boost_round=2)
    new_model = fb.train(BASE, x_new, label=y_new, num_boost_round=4)
    path = tmp_path / "replace.json"
    old_model.save_model(str(path), quiet=True)
    old_bytes = path.read_bytes()
    siblings_before = {child.name for child in tmp_path.iterdir() if child != path}

    new_model.save_model(str(path), quiet=True, model_io_threads=4)

    assert path.read_bytes() != old_bytes
    loaded = fb.Model.load_model(str(path), quiet=True)
    assert loaded.num_trees == new_model.num_trees
    assert loaded.predict(x_new, output_margin=True).tobytes() == new_model.predict(
        x_new, output_margin=True
    ).tobytes()
    assert {child.name for child in tmp_path.iterdir() if child != path} == siblings_before


def test_concurrent_model_loads_and_saves_match_immutable_cpu_model(tmp_path):
    x, y = toy(n=120, m=5, seed=21)
    model = fb.train({**BASE, "nthread": 1}, x, label=y, num_boost_round=2, quiet=True)
    baseline_path = tmp_path / "immutable-baseline.json"
    model.save_model(str(baseline_path), quiet=True, model_io_threads=0)
    baseline_bytes = baseline_path.read_bytes()
    expected_prediction = model.predict(x, output_margin=True, use_gpu=False).tobytes()

    def load_predict_save(index):
        loaded = fb.Model.load_model(
            str(baseline_path), quiet=True, model_io_threads=0, ingest_threads=0
        )
        prediction = loaded.predict(x, output_margin=True, use_gpu=False).tobytes()
        saved_path = tmp_path / f"immutable-worker-{index}.json"
        loaded.save_model(str(saved_path), quiet=True, model_io_threads=0)
        return prediction, saved_path.read_bytes()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(load_predict_save, range(4)))

    assert all(prediction == expected_prediction for prediction, _ in results)
    assert all(saved == baseline_bytes for _, saved in results)


def test_concurrent_same_path_saves_commit_complete_models_without_temp_leaks(tmp_path):
    x, y = toy(n=120, m=5, seed=22)
    model_a = fb.train({**BASE, "nthread": 1}, x, label=y, num_boost_round=3, quiet=True)
    model_b = fb.train({**BASE, "nthread": 1}, x, label=y, num_boost_round=5, quiet=True)
    expected_a_path = tmp_path / "expected-a.json"
    expected_b_path = tmp_path / "expected-b.json"
    shared_path = tmp_path / "shared-model.json"
    model_a.save_model(str(expected_a_path), quiet=True, model_io_threads=0)
    model_b.save_model(str(expected_b_path), quiet=True, model_io_threads=0)
    expected_a = expected_a_path.read_bytes()
    expected_b = expected_b_path.read_bytes()
    assert expected_a != expected_b

    models = [model_a, model_b] * 4

    def save_shared(model):
        model.save_model(str(shared_path), quiet=True, model_io_threads=0)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(save_shared, models))

    final_bytes = shared_path.read_bytes()
    assert final_bytes in (expected_a, expected_b)
    matching_model = model_a if final_bytes == expected_a else model_b
    loaded = fb.Model.load_model(str(shared_path), quiet=True, model_io_threads=0, ingest_threads=0)
    assert loaded.predict(x, output_margin=True, use_gpu=False).tobytes() == matching_model.predict(
        x, output_margin=True, use_gpu=False
    ).tobytes()
    assert list(tmp_path.glob(".ferrisboost-save-*.tmp")) == []


def test_model_io_progress_and_quiet(tmp_path, capfd):
    x, y = toy(n=80)
    model = fb.train(BASE, x, label=y, num_boost_round=2)
    capfd.readouterr()
    path = tmp_path / "logged.json"
    model.save_model(str(path))
    saved = capfd.readouterr().err
    assert "MODEL_SAVE start" in saved and "MODEL_SAVE complete" in saved
    assert "bytes_total=" in saved and "model_io_threads=auto" in saved and "workers=1" in saved

    fb.Model.load_model(str(path))
    loaded = capfd.readouterr().err
    assert "MODEL_LOAD start" in loaded and "MODEL_LOAD complete" in loaded

    model.save_model(str(tmp_path / "quiet.json"), quiet=True)
    fb.Model.load_model(str(path), quiet=True)
    assert capfd.readouterr().err == ""

    model.save_model(str(tmp_path / "auto.json"), model_io_threads=0)
    fb.Model.load_model(str(path), model_io_threads=0)


def test_xgboost_can_load_our_model(tmp_path):
    xgb = pytest.importorskip("xgboost")
    x, y = toy()
    model = fb.train(BASE, x, label=y, num_boost_round=5)
    path = tmp_path / "m.json"
    model.save_model(str(path))

    bst = xgb.Booster(model_file=str(path))
    theirs = bst.predict(xgb.DMatrix(x), output_margin=True)
    ours = model.predict(x, output_margin=True)
    assert np.allclose(ours, theirs, atol=1e-6), "XGBoost 读我们的模型算出来不一样"


def test_we_can_load_an_xgboost_model(tmp_path):
    xgb = pytest.importorskip("xgboost")
    x, y = toy()
    path = tmp_path / "x.json"
    bst = xgb.train({"objective": "binary:logistic", "max_depth": 3, "eta": 0.3,
                     "base_score": 0.5, "tree_method": "hist", "nthread": 1},
                    xgb.DMatrix(x, label=y), num_boost_round=5)
    bst.save_model(str(path))

    ours = fb.Model.load_model(str(path))
    assert np.allclose(ours.predict(x, output_margin=True),
                       bst.predict(xgb.DMatrix(x), output_margin=True), atol=1e-6)


# ---------------------------------------------------------------- 文件入口
def test_csv_and_parquet_entries(tmp_path):
    pd = pytest.importorskip("pandas")
    x, y = toy(n=200)
    df = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
    df["target"] = y

    csv_path = tmp_path / "d.csv"
    pq_path = tmp_path / "d.parquet"
    df.to_csv(csv_path, index=False)
    df.to_parquet(pq_path, index=False)

    from_mem = fb.train(BASE, x, label=y, num_boost_round=4)
    from_csv = fb.train(BASE, str(csv_path), label="target", num_boost_round=4)
    from_pq = fb.train(BASE, str(pq_path), label="target", num_boost_round=4)

    ref = from_mem.predict(x, output_margin=True)
    assert from_csv.predict(x, output_margin=True).tobytes() == ref.tobytes()
    assert from_pq.predict(x, output_margin=True).tobytes() == ref.tobytes()


def test_float64_file_inputs_share_float32_quantization_semantics(tmp_path):
    """Parquet/CSV/CSV.gz cast numeric input to f32 before cuts are built."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    n = 320
    row = np.arange(n, dtype=np.float64)
    # Adjacent f64 values within each pair differ, but the perturbation is below
    # one f32 ULP around 1.0. Comparing against the explicitly rounded NumPy
    # path makes the precision boundary observable rather than incidental.
    f0 = 1.0 + (row // 2) * np.float64(2.0**-20) + (row % 2) * np.float64(2.0**-40)
    f1 = np.sin(row / 17.0).astype(np.float64) + (row % 3) * np.float64(2.0**-45)
    f2 = ((row % 11) - 5.0).astype(np.float64)
    f1[::37] = np.nan
    x64 = np.column_stack((f0, f1, f2))
    y64 = ((row % 7) < 3).astype(np.float64)

    parquet = tmp_path / "precision.parquet"
    csv = tmp_path / "precision.csv"
    csv_gz = tmp_path / "precision.csv.gz"
    table = pa.table({"f0": f0, "f1": f1, "f2": f2, "target": y64})
    pq.write_table(table, parquet, row_group_size=43)
    rows = np.column_stack((x64, y64))
    header = ["f0", "f1", "f2", "target"]

    def write_csv(path, opener):
        with opener(path, "wt", newline="") as stream:
            writer = csv_module.writer(stream)
            writer.writerow(header)
            for values in rows:
                writer.writerow(["" if np.isnan(value) else format(value, ".17g")
                                 for value in values])

    write_csv(csv, open)
    write_csv(csv_gz, gzip.open)

    params = {**BASE, "cols_per_block": 2, "max_bin": 64}
    models = [
        fb.train(params, x64.astype(np.float32), label=y64.astype(np.float32),
                 num_boost_round=6, quiet=True),
        *(fb.train(params, path, label="target", num_boost_round=6, quiet=True)
          for path in (parquet, csv, csv_gz)),
    ]
    model_bytes = []
    for index, model in enumerate(models):
        path = tmp_path / f"precision-model-{index}.json"
        model.save_model(str(path), quiet=True)
        model_bytes.append(path.read_bytes())
    # NumPy is positional while files carry names, so its JSON metadata differs;
    # all three named file formats must still be byte-identical.
    assert model_bytes[1] == model_bytes[2] == model_bytes[3]

    expected = models[0].predict(x64.astype(np.float32), output_margin=True).tobytes()
    for model, path in zip(models[1:], (parquet, csv, csv_gz)):
        assert model.predict(path, output_margin=True).tobytes() == expected


@pytest.mark.parametrize("fmt", ["parquet", "csv", "csv.gz"])
@pytest.mark.parametrize("multi", [False, True])
def test_ingest_threads_preserve_models_and_row_order(tmp_path, fmt, multi):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    x, y = toy(n=800, m=12, seed=23)
    names = [f"f{i}" for i in range(x.shape[1])]

    ranges = [(0, len(x))] if not multi else [(0, 317), (317, len(x))]
    paths = []
    for index, (start, stop) in enumerate(ranges):
        path = tmp_path / f"part-{index}.{fmt}"
        if fmt == "parquet":
            columns = {name: x[start:stop, col] for col, name in enumerate(names)}
            columns["target"] = y[start:stop]
            pq.write_table(pa.table(columns), path, row_group_size=73)
        else:
            np.savetxt(
                path,
                np.column_stack((x[start:stop], y[start:stop])),
                delimiter=",",
                header=",".join([*names, "target"]),
                comments="",
            )
        paths.append(path)

    data = paths if multi else paths[0]
    models = []
    for ingest_threads in (0, 1, 8):
        models.append(
            fb.train(
                {**BASE, "ingest_threads": ingest_threads, "cols_per_block": 4},
                data,
                label="target",
                num_boost_round=4,
                quiet=True,
            )
        )
    saved = []
    for index, model in enumerate(models):
        path = tmp_path / f"model-{index}-{fmt}-{multi}.json"
        model.save_model(str(path), quiet=True)
        saved.append(path.read_bytes())
    assert saved[0] == saved[1] == saved[2]
    reference = models[0].predict(data, predict_threads=1).tobytes()
    predictions = [
        model.predict(data, predict_threads=threads).tobytes()
        for model in models
        for threads in (0, 1, 2, 4)
    ]
    assert all(prediction == reference for prediction in predictions)


def test_file_prediction_compacts_used_features_but_validates_full_schema(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rng = np.random.default_rng(20260908)
    x = np.zeros((1200, 8), dtype=np.float32)
    x[:, 3] = rng.normal(size=len(x))
    x[::37, 3] = np.nan
    y = (np.nan_to_num(x[:, 3], nan=-1.0) > 0).astype(np.float32)
    names = [f"f{i}" for i in range(x.shape[1])]
    train_path = tmp_path / "compact-train.parquet"
    pq.write_table(
        pa.table({**{name: x[:, i] for i, name in enumerate(names)}, "target": y}),
        train_path,
    )
    predict_path = tmp_path / "compact-predict-reversed.parquet"
    pq.write_table(
        pa.table({**{names[i]: x[:, i] for i in reversed(range(x.shape[1]))}, "target": y}),
        predict_path,
    )
    model = fb.train(
        {**BASE, "max_depth": 3, "nthread": 1},
        train_path,
        label="target",
        num_boost_round=8,
        quiet=True,
    )

    before = tmp_path / "canonical-before.json"
    model.save_model(str(before), quiet=True)
    for n_trees in (0, 1, model.num_trees, model.num_trees + 3):
        for output_margin in (False, True):
            want = model.predict(
                x, output_margin=output_margin, n_trees=n_trees, predict_threads=1
            )
            for threads in (1, 4):
                got = model.predict(
                    predict_path,
                    output_margin=output_margin,
                    n_trees=n_trees,
                    predict_threads=threads,
                )
                assert got.tobytes() == want.tobytes()

            # Exercise the same compacted file path through the streaming
            # Parquet writer, including both margins and transformed scores.
            output = tmp_path / f"compact-{n_trees}-{int(output_margin)}.parquet"
            rows = model.predict_to_parquet(
                predict_path,
                str(output),
                output_margin=output_margin,
                n_trees=n_trees,
                predict_threads=4,
            )
            values = pq.read_table(output).column("prediction").combine_chunks().to_numpy()
            assert rows == len(x)
            assert values.tobytes() == want.tobytes()

    after = tmp_path / "canonical-after.json"
    model.save_model(str(after), quiet=True)
    assert before.read_bytes() == after.read_bytes()

    # f7 is constant and cannot participate in a split, but it remains part of
    # the canonical model schema. Compaction must never weaken schema checks.
    missing_unused = tmp_path / "missing-unused.parquet"
    pq.write_table(
        pa.table({name: x[:, i] for i, name in enumerate(names[:-1])}),
        missing_unused,
    )
    with pytest.raises(ValueError, match="f7"):
        model.predict(missing_unused)


def test_predict_to_parquet_matches_file_prediction_and_order(tmp_path, capfd):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    x, y = toy(n=900, m=8, seed=37)
    names = [f"f{i}" for i in range(x.shape[1])]

    train_path = tmp_path / "train.parquet"
    pq.write_table(
        pa.table({**{name: x[:, i] for i, name in enumerate(names)}, "target": y}),
        train_path,
    )
    model = fb.train(
        {**BASE, "max_depth": 4, "nthread": 1, "ingest_threads": 0},
        train_path,
        label="target",
        num_boost_round=12,
    )

    input_dir = tmp_path / "predict-parts"
    input_dir.mkdir()
    for part, (start, stop) in enumerate(((0, 317), (317, len(x)))):
        # Physical column order differs from the canonical model schema.
        columns = {
            names[i]: x[start:stop, i]
            for i in reversed(range(x.shape[1]))
        }
        columns["target"] = y[start:stop]
        pq.write_table(
            pa.table(columns),
            input_dir / f"part-{part:02d}.parquet",
            row_group_size=73,
        )

    capfd.readouterr()
    expected = model.predict(
        input_dir,
        output_margin=True,
        predict_threads=1,
    )
    capfd.readouterr()
    for threads in (0, 4):
        output = tmp_path / f"predictions-{threads}.parquet"
        rows = model.predict_to_parquet(
            input_dir,
            str(output),
            output_margin=True,
            predict_threads=threads,
            prediction_column="score",
        )
        log = capfd.readouterr().err
        assert rows == len(x)
        assert "PREDICT_OUTPUT start" in log
        assert "PREDICT_OUTPUT complete" in log
        assert "writer_workers=1" in log
        table = pq.read_table(output)
        assert table.schema.names == ["score"]
        assert table.schema.field("score").type == pa.float32()
        values = table.column("score").combine_chunks().to_numpy()
        assert values.dtype == np.float32
        assert values.tobytes() == expected.tobytes()


def test_predict_to_parquet_accepts_headless_csv(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    x, y = toy(n=240, m=5, seed=41)
    training = np.column_stack((x[:, :2], y, x[:, 2:]))
    train_path = tmp_path / "headless-train.csv"
    np.savetxt(train_path, training, delimiter=",")
    model = fb.train(
        BASE,
        train_path,
        label=2,
        header=False,
        num_boost_round=5,
        quiet=True,
    )

    predict_path = tmp_path / "headless-predict.csv"
    np.savetxt(predict_path, x, delimiter=",")
    expected = model.predict(
        predict_path,
        output_margin=True,
        header=False,
        predict_threads=1,
    )
    output = tmp_path / "headless-output.parquet"
    rows = model.predict_to_parquet(
        predict_path,
        str(output),
        output_margin=True,
        header=False,
        predict_threads=0,
    )
    values = pq.read_table(output).column("prediction").combine_chunks().to_numpy()
    assert rows == len(x)
    assert values.tobytes() == expected.tobytes()


def test_predict_to_parquet_rejects_overwrite_and_removes_failed_output(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    x, y = toy(n=180, m=5, seed=43)
    names = [f"f{i}" for i in range(x.shape[1])]
    valid = tmp_path / "valid.parquet"
    pq.write_table(
        pa.table({**{name: x[:, i] for i, name in enumerate(names)}, "target": y}),
        valid,
    )
    model = fb.train(
        BASE,
        valid,
        label="target",
        num_boost_round=4,
        quiet=True,
    )

    missing = tmp_path / "missing.parquet"
    pq.write_table(
        pa.table({name: x[:, i] for i, name in enumerate(names[:-1])}),
        missing,
    )
    incomplete = tmp_path / "must-be-removed.parquet"
    with pytest.raises(ValueError, match="f4"):
        model.predict_to_parquet(missing, str(incomplete))
    assert not incomplete.exists()

    existing = tmp_path / "existing.parquet"
    existing.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="not overwriting"):
        model.predict_to_parquet(valid, str(existing))
    assert existing.read_bytes() == b"keep"

    with pytest.raises(ValueError, match=r"\.parquet|\.pq"):
        model.predict_to_parquet(valid, str(tmp_path / "bad.csv"))
    with pytest.raises(ValueError, match="prediction_column"):
        model.predict_to_parquet(
            valid,
            str(tmp_path / "empty-column.parquet"),
            prediction_column="   ",
        )
    with pytest.raises(ValueError, match="only accepts a file path"):
        model.predict_to_parquet(x, str(tmp_path / "numpy.parquet"))


def test_io_thread_auto_and_negative_validation():
    x, y = toy(n=20)
    fb.train({**BASE, "ingest_threads": 0}, x, label=y, num_boost_round=1)
    fb.train({**BASE, "model_io_threads": 0}, x, label=y, num_boost_round=1)
    with pytest.raises(ValueError, match="ingest_threads"):
        fb.train({**BASE, "ingest_threads": -1}, x, label=y, num_boost_round=1)
    with pytest.raises(ValueError, match="model_io_threads"):
        fb.train({**BASE, "model_io_threads": -1}, x, label=y, num_boost_round=1)


def test_headless_csv_uses_positional_label_and_predicts_files(tmp_path):
    """header=False must not consume the first data row as a header."""
    x, y = toy(n=200)
    rows = np.column_stack((x[:, :2], y, x[:, 2:]))
    path = tmp_path / "headless.csv"
    np.savetxt(path, rows, delimiter=",")

    model = fb.train(BASE, path, label=2, header=False, num_boost_round=4)
    want = model.predict(x, output_margin=True)

    predict_path = tmp_path / "headless-predict.csv"
    np.savetxt(predict_path, x, delimiter=",")
    got = model.predict(predict_path, output_margin=True, header=False)
    assert isinstance(got, np.ndarray)
    assert got.dtype == np.float32
    assert got.shape == (len(x),)
    assert got.tobytes() == want.tobytes()

    saved = tmp_path / "positional.json"
    model.save_model(str(saved))
    loaded = fb.Model.load_model(str(saved))
    assert loaded.predict(predict_path, output_margin=True, header=False).tobytes() == want.tobytes()


def test_file_ingest_progress_reports_resolved_workers_and_quiet(tmp_path, capfd):
    x, y = toy(n=200)
    path = tmp_path / "progress.csv.gz"
    names = [f"f{i}" for i in range(x.shape[1])]
    np.savetxt(
        path,
        np.column_stack((x, y)),
        delimiter=",",
        header=",".join([*names, "target"]),
        comments="",
    )
    fb.train(
        {**BASE, "ingest_threads": 4, "cols_per_block": 2},
        path,
        label="target",
        num_boost_round=1,
    )
    log = capfd.readouterr().err
    assert "INGEST start" in log and "INGEST complete" in log
    assert "files=1" in log and "ingest_threads=4" in log and "workers=3" in log
    assert "rows=200" in log

    fb.train(
        {**BASE, "ingest_threads": 0, "cols_per_block": 2},
        path,
        label="target",
        num_boost_round=1,
    )
    auto_log = capfd.readouterr().err
    assert "ingest_threads=auto" in auto_log and "workers=" in auto_log

    fb.train(
        {**BASE, "ingest_threads": 4, "cols_per_block": 2},
        path,
        label="target",
        num_boost_round=1,
        quiet=True,
    )
    assert capfd.readouterr().err == ""


def test_headless_csv_rejects_bad_label_and_schema_mode_mix(tmp_path):
    x, y = toy(n=40)
    rows = np.column_stack((x, y))
    path = tmp_path / "headless.csv"
    np.savetxt(path, rows, delimiter=",")

    with pytest.raises(ValueError, match="label|column index|out of range"):
        fb.train(BASE, path, label=99, header=False, num_boost_round=2)
    with pytest.raises(ValueError, match="label|column index"):
        fb.train(BASE, path, label="target", header=False, num_boost_round=2)

    model = fb.train(BASE, path, label=x.shape[1], header=False, num_boost_round=2)
    with pytest.raises(ValueError, match="header=False"):
        model.predict(path)

    named = tmp_path / "named.csv"
    np.savetxt(named, rows, delimiter=",", header="f0,f1,f2,f3,f4,target", comments="")
    named_model = fb.train(BASE, named, label="target", num_boost_round=2)
    with pytest.raises(ValueError, match="named features cannot predict on a positional"):
        named_model.predict(path, header=False)


def test_missing_file_is_a_clear_error():
    with pytest.raises((ValueError, FileNotFoundError)):
        fb.train(BASE, "/nope/does_not_exist.parquet", label="target", num_boost_round=2)


# ---------------------------------------------------------------- 形状 / GIL
def test_shape_mismatch_messages():
    x, y = toy()
    with pytest.raises(ValueError, match="label has"):
        fb.train(BASE, x, label=y[:10], num_boost_round=2)
    model = fb.train(BASE, x, label=y, num_boost_round=2)
    with pytest.raises(ValueError, match="trained on 5 features"):
        model.predict(x[:, :2])


@pytest.mark.parametrize("objective", ["binary:logistic", "reg:squarederror"])
def test_predict_accepts_all_numpy_2d_layouts(objective):
    """`Model.predict` 是直接暴露的 Rust API，不能假定调用者先走 train。"""
    x, y = toy(n=120, m=5, seed=7)
    if objective == "reg:squarederror":
        y = (x[:, 0] * 0.5 - x[:, 1] * 0.25).astype(np.float32)
    model = fb.train({**BASE, "objective": objective}, x, label=y, num_boost_round=4)

    fortran = np.asfortranarray(x)
    padded = np.empty((x.shape[0], x.shape[1] + 2), dtype=np.float32)
    padded[:, :x.shape[1]] = x
    strided = padded[:, :x.shape[1]]
    assert fortran.flags["F_CONTIGUOUS"] and not fortran.flags["C_CONTIGUOUS"]
    assert not strided.flags["C_CONTIGUOUS"]

    want = model.predict(x, output_margin=True, predict_threads=1).tobytes()
    for threads in (0, 1, 2, 4):
        assert model.predict(
            x, output_margin=True, predict_threads=threads
        ).tobytes() == want
        assert model.predict(
            fortran, output_margin=True, predict_threads=threads
        ).tobytes() == want
        assert model.predict(
            strided, output_margin=True, predict_threads=threads
        ).tobytes() == want

def test_gil_is_released_during_training():
    """训练时要放掉 GIL,否则调用方的其它线程会被卡住。"""
    import threading
    import time

    x, y = toy(n=4000, m=20)
    ticks = []
    stop = threading.Event()

    def ticker():
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.001)

    t = threading.Thread(target=ticker)
    t.start()
    fb.train({**BASE, "max_depth": 6, "nthread": 1}, x, label=y, num_boost_round=30)
    stop.set()
    t.join()
    assert len(ticks) > 5, f"训练期间别的线程只跑了 {len(ticks)} 次,GIL 大概没放开"


def test_gil_is_released_during_numpy_prediction():
    """NumPy scoring can be long-running and must not retain the Python GIL."""
    import threading
    import time

    x, y = toy(n=4000, m=20, seed=91)
    model = fb.train(
        {**BASE, "max_depth": 6, "nthread": 1},
        x,
        label=y,
        num_boost_round=30,
    )
    # Long enough to span many scheduler ticks on every platform (Windows'
    # default timer resolution is ~15.6 ms, so a ~15 ms prediction is too short).
    predict_x = np.tile(x, (200, 1))
    ticks = []
    stop = threading.Event()

    def ticker():
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.001)

    thread = threading.Thread(target=ticker)
    thread.start()
    started = time.perf_counter()
    model.predict(predict_x, predict_threads=1)
    elapsed = time.perf_counter() - started
    stop.set()
    thread.join()
    # With the GIL held the ticker cannot run at all; with it released it wakes
    # at least once per ~16 ms timer tick. Require a third of that rate.
    expected = elapsed / 0.016
    assert len(ticks) > max(5, expected / 3), (
        f"prediction 期间别的线程只跑了 {len(ticks)} 次(用时 {elapsed * 1000:.0f} ms),GIL 大概没放开"
    )


# ---------------------------------------------------------------- 量化缓存
def _write_parquet(tmp_path, n=400, m=6, seed=0):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    x, y = toy(n=n, m=m, seed=seed)
    df = pd.DataFrame(x, columns=[f"f{i}" for i in range(m)])
    df["target"] = y
    path = tmp_path / "d.parquet"
    df.to_parquet(path, index=False)
    return path, x, y


def test_cache_budget_must_not_be_negative(tmp_path):
    path, x, y = _write_parquet(tmp_path)
    with pytest.raises(ValueError, match="cache_budget_bytes"):
        fb.train({**BASE, "cache_budget_bytes": -1}, str(path), label="target",
                 num_boost_round=2)


def test_cache_path_accepts_pathlib(tmp_path):
    """pathlib.Path 和 str 都该收 —— 用户手里多半是 Path。"""
    path, x, y = _write_parquet(tmp_path)
    model = fb.train({**BASE, "cache_path": tmp_path / "cache_dir"}, str(path),
                     label="target", num_boost_round=3)
    assert (tmp_path / "cache_dir" / "manifest.json").exists()
    assert model.num_trees == 3


def test_same_cache_path_twice_gives_identical_margins(tmp_path):
    """第二次跑跳过 cuts 扫描和量化,但预测必须**逐位相同**。

    缓存复用最危险的失败方式不是报错,是悄悄用了不同的 bin —— 那样
    模型会变而没人知道。
    """
    path, x, y = _write_parquet(tmp_path)
    cache = tmp_path / "reuse"
    p = {**BASE, "cache_path": cache}
    first = fb.train(p, str(path), label="target", num_boost_round=5)
    second = fb.train(p, str(path), label="target", num_boost_round=5)
    assert (first.predict(x, output_margin=True).tobytes()
            == second.predict(x, output_margin=True).tobytes())


def test_cache_rejects_a_different_max_bin(tmp_path):
    """换了 max_bin,缓存里的 bin 就没意义了,必须报错不是静默复用。"""
    path, x, y = _write_parquet(tmp_path)
    cache = tmp_path / "mb"
    fb.train({**BASE, "max_bin": 64, "cache_path": cache}, str(path),
             label="target", num_boost_round=2)
    with pytest.raises(ValueError, match="max_bin|cache"):
        fb.train({**BASE, "max_bin": 32, "cache_path": cache}, str(path),
                 label="target", num_boost_round=2)


def test_cache_matches_no_cache_bit_for_bit(tmp_path):
    """开不开缓存都只是取数路径,数值不该有任何差别。"""
    path, x, y = _write_parquet(tmp_path)
    plain = fb.train(BASE, str(path), label="target", num_boost_round=4)
    cached = fb.train({**BASE, "cache_path": tmp_path / "c"}, str(path),
                      label="target", num_boost_round=4)
    # 0 = 强制落盘
    spilled = fb.train({**BASE, "cache_budget_bytes": 0}, str(path),
                       label="target", num_boost_round=4)
    ref = plain.predict(x, output_margin=True).tobytes()
    assert cached.predict(x, output_margin=True).tobytes() == ref
    assert spilled.predict(x, output_margin=True).tobytes() == ref
