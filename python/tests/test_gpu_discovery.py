"""Discovery should not depend on matching ordinals or expose persistent identifiers."""
import os
import subprocess
import sys

import ferrisboost as fb


def test_list_gpus_schema():
    assert "list_gpus" in fb.__all__
    rows = fb.list_gpus()
    assert isinstance(rows, list)
    for row in rows:
        assert set(row) == {"name", "cuda", "vulkan"}
        assert isinstance(row["name"], str)
        assert row["cuda"] is not None or row["vulkan"] is not None
    for backend in ("cuda", "vulkan"):
        selectors = [row[backend] for row in rows if row[backend] is not None]
        assert len(set(selectors)) == len(selectors)
        for selector in selectors:
            prefix, ordinal = selector.split(":")
            assert prefix == backend and ordinal.isdecimal()


def test_list_gpus_no_visible_adapters(tmp_path):
    # Start with fresh drivers in a child. No global environment changes.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    for key in ("VK_ICD_FILENAMES", "VK_DRIVER_FILES"):
        env[key] = str(tmp_path / "absent.json")
    env.pop("VK_ADD_DRIVER_FILES", None)
    subprocess.run(
        [sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
         "import ferrisboost as f; assert f.list_gpus() == []",
         os.path.dirname(os.path.dirname(fb.__file__))],
        env=env, check=True, timeout=60,
    )
