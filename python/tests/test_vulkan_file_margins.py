"""Ordered Vulkan file inference with batch-local starting margins."""

import numpy as np
import pytest

import ferrisboost as fb

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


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
        pytest.skip("No Vulkan adapter")
    return f"vulkan:{devices[0]['index']}"


def train_named(tmp_path, groups, *, custom_objective=None):
    x = np.arange(300, dtype=np.float32) % 15
    train = tmp_path / "train.parquet"
    pq.write_table(pa.table({"x": x, "unused": x * 0, "y": x // 5}), train)
    params = dict(objective="reg:squarederror", max_depth=2, nthread=1)
    if custom_objective is not None:
        params["custom_objective"] = custom_objective
    if groups > 1:
        params.update(objective="multi:softprob", num_class=groups)
    return fb.train(params, str(train), label="y", num_boost_round=3, quiet=True)


@pytest.mark.parametrize("fmt,groups", [("csv", 1), ("parquet", 3)])
def test_ordered_file_margins(adapter, tmp_path, fmt, groups):
    model = train_named(tmp_path, groups)
    n = 9017
    x = np.arange(n, dtype=np.float32) % 15
    x[::13] = -99
    base = (np.arange(n * groups, dtype=np.float32).reshape(n, groups) % 17) / 8
    base[::31, 0] = -99  # A feature sentinel remains a real starting margin.
    names = [f"init{i}" for i in range(groups)]
    paths = []
    for part, rows in enumerate((slice(0, 9001), slice(9001, None))):
        cols = {"unused": x[rows] * 0, "x": x[rows]}
        cols.update({name: base[rows, i] for i, name in enumerate(names)})
        if part:
            cols = dict(reversed(list(cols.items())))
        path = str(tmp_path / f"part{part}.{fmt}")
        if fmt == "csv":
            import pyarrow.csv as csv
            csv.write_csv(pa.table(cols), path)
        else:
            pq.write_table(pa.table(cols), path, row_group_size=3000)
        paths.append(path)

    data = [paths[1], paths[0], paths[1]]
    dense = np.column_stack((x, x * 0))
    for raw in (True, False):
        opts = dict(device=adapter, missing=-99, output_margin=raw, iteration_range=(1, 3))
        expected = model.predict(dense, base_margin=base if groups > 1 else base[:, 0], **opts)
        opts["base_margin"] = names if groups > 1 else names[0]
        np.testing.assert_array_equal(model.predict(data, **opts), expected)
        dst = str(tmp_path / f"pred-{raw}.parquet")
        assert model.predict_to_parquet(data, dst, **opts) == n
        table = pq.read_table(dst)
        actual = np.column_stack([c.to_numpy() for c in table.columns])
        np.testing.assert_array_equal(actual.reshape(expected.shape), expected)


def test_link_and_late_invalid_margin(adapter, tmp_path):
    def squared_error(margin, labels):
        return np.ascontiguousarray(margin - labels), np.ones_like(labels)

    objective = fb.CustomObjective("file_margin_link", squared_error)
    model = train_named(tmp_path, 1, custom_objective=objective)
    paths = []
    for i in range(2):
        path = str(tmp_path / f"part{i}.parquet")
        pq.write_table(pa.table({"x": [1., 7.], "unused": [0., 0.],
                                 "init": [0.5, np.nan if i else 1.]}), path)
        paths.append(path)
    seen = []

    def offset(raw):
        seen.append(len(raw))
        return raw + np.float32(0.25)

    model.set_prediction_link("offset", callback=offset)
    opts = dict(device=adapter, base_margin="init")
    raw = model.predict(paths[0], output_margin=True, **opts)
    assert not seen
    np.testing.assert_array_equal(model.predict(paths[0], **opts), raw + np.float32(0.25))
    dst = tmp_path / "result.parquet"
    for write in (False, True):
        seen.clear()
        with pytest.raises(ValueError, match="base_margin.*init"):
            if write:
                model.predict_to_parquet(paths, str(dst), **opts)
            else:
                model.predict(paths, **opts)
        # A whole-file margin prepass would fail before the first link call.
        assert seen == [2]
        assert not dst.exists()

    def fail(raw):
        raise LookupError("link failed")

    model.set_prediction_link("fail", callback=fail)
    with pytest.raises(LookupError, match="link failed"):
        model.predict_to_parquet(paths[0], str(dst), **opts)
    assert not dst.exists()

    dst.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        model.predict_to_parquet(paths[0], str(dst), **opts)
    assert dst.read_bytes() == b"keep"


def test_file_margin_names_checked_before_device_open(tmp_path):
    model = train_named(tmp_path, 3)
    src = str(tmp_path / "train.parquet")
    for names, message in [(["a"], "outputs"), (["a", "a", "b"], "duplicate"),
                           (["a", "b", "unused"], "also a feature")]:
        with pytest.raises(ValueError, match=message):
            model.predict(src, device="vulkan", base_margin=names)
