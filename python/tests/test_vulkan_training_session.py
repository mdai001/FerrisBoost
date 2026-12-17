"""Scope, failure and data isolation for reusable Vulkan training devices."""
import numpy as np
import pytest

import ferrisboost as fb


def test_vulkan_training_session_is_lazy_and_clears_on_error():
    with pytest.raises(LookupError, match="caller"):
        with fb.vulkan_training_session():
            with pytest.raises(RuntimeError, match="nested"):
                with fb.vulkan_training_session():
                    pass
            raise LookupError("caller")
    with fb.vulkan_training_session():
        pass


def test_vulkan_training_session_fresh_columns_and_callback_recovery(tmp_path):
    try:
        devices = fb.vulkan_devices()
    except RuntimeError as error:
        if str(error).startswith(("load Vulkan loader", "create Vulkan instance", "Vulkan 1.1")):
            pytest.skip("Vulkan unavailable")
        raise
    if not devices:
        pytest.skip("Vulkan unavailable")
    params = dict(device=f"vulkan:{devices[0]['index']}", max_depth=2,
                  objective="binary:logistic", nthread=2, seed=17)
    rng = np.random.default_rng(2026)
    a, b = (rng.standard_normal((512, 5), dtype="f") for _ in range(2))

    def fit(x, **kwargs):
        y = (x[:, 3] > x[:, 0]).astype("f")
        model = fb.train(params, x, label=y, num_boost_round=3, quiet=True, **kwargs)
        path = tmp_path / "model.json"
        model.save_model(str(path), quiet=True)
        return path.read_bytes()

    def fail(i, metrics):
        raise LookupError("from callback")

    expected = [fit(a), fit(b)]
    assert expected[0] != expected[1]
    with fb.vulkan_training_session():
        assert [fit(a), fit(b)] == expected
        with pytest.raises(LookupError, match="from callback"):
            fit(a, callbacks=[fail])
        assert fit(a) == expected[0]
    assert fit(b) == expected[1]
