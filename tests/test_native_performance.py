"""Exercise the comparison on a real slowdown without changing the working tree."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(
    os.getenv("FAULTWATCH_PERF_TEST") != "1", reason="Requires native build and ONNX"
)
def test_detects_extra_inference_and_retained_memory(tmp_path):
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "native", tmp_path / "native")
    for name in ("artifacts", "data", ".local"):
        (tmp_path / name).symlink_to(root / name, target_is_directory=True)
    (tmp_path / "scripts").mkdir()
    script = shutil.copy(root / "scripts/compare_native.py", tmp_path / "scripts")

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("add", "native")
    git("commit", "--no-gpg-sign", "-qm", "Baseline")
    engine = tmp_path / "native/src/engine.cpp"
    call = "    predict_features(features, predictions);"
    extra = "    static std::vector<char> retained(32 * 1024 * 1024, 1);"
    engine.write_text(engine.read_text().replace(call, "\n".join([extra, call, call, call])))
    git("commit", "--no-gpg-sign", "-qam", "Retain 32 MiB and perform inference three times")

    summary = subprocess.check_output(
        [sys.executable, script, "HEAD~1", "HEAD", "--trials", "4", "--rss-pct", "25"],
        cwd=tmp_path,
        text=True,
    )
    print(summary)
    assert summary.count("**Review**") == 3
    assert "+25%" in summary
