"""Compare two trusted Git revisions using the current native benchmark harness."""

import argparse
import io
import math
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts/fd001-v1/model.onnx"
DATA = ROOT / "data/fd001/test_FD001.txt"
METRICS = ("CPU time (ms)", "Peak RSS (MiB)", "Mean prediction (µs)")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def build(commit, directory, runtime):
    # Change only the engine sources. Keep the caller and build flags identical.
    archive = git("archive", commit, "native/src", "native/include")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
        tree.extractall(directory, filter="data")
    source = directory / "native"
    shutil.copy(ROOT / "native/CMakeLists.txt", source)
    shutil.copytree(ROOT / "native/benchmarks", source / "benchmarks")
    output = directory / "build"
    options = ["-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF", "-DFAULTWATCH_BUILD_PYTHON=OFF"]
    if runtime.is_dir():
        options.append(f"-DFETCHCONTENT_SOURCE_DIR_ONNXRUNTIME={runtime}")
    subprocess.run(["cmake", "-S", source, "-B", output, *options], check=True, stdout=sys.stderr)
    target = "faultwatch-worker-bench"
    subprocess.run(
        ["cmake", "--build", output, "--target", target, "--parallel", "3"],
        check=True,
        stdout=sys.stderr,
    )
    return output / target


def measure(binaries, trials):
    samples = [[], []]
    reference = None
    for trial in range(trials):
        for side in (0, 1) if trial % 2 == 0 else (1, 0):
            result = subprocess.check_output([binaries[side], MODEL, DATA, "--predict"], text=True)
            cpu, rss, latency, checksum = map(float, result.split(","))
            if not all(math.isfinite(x) and x > 0 for x in (cpu, rss, latency, checksum)):
                raise ValueError("Invalid benchmark result")
            if reference is None:
                reference = checksum
            if not math.isclose(checksum, reference, rel_tol=1e-6):
                raise ValueError(
                    "Prediction checksums differ. Check native parity before comparing."
                )
            samples[side].append((cpu, rss, latency))
    return [[statistics.median(column) for column in zip(*runs)] for runs in samples]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate", nargs="?", default="HEAD")
    parser.add_argument("--trials", type=int, default=6)
    for metric in ("cpu", "rss", "latency"):
        parser.add_argument(f"--{metric}-pct", type=float, default=15, help="Allowed increase (%%)")
    args = parser.parse_args()
    limits = (args.cpu_pct, args.rss_pct, args.latency_pct)
    if args.trials < 2 or any(not math.isfinite(x) or x < 0 for x in limits):
        parser.error("Use at least two trials and finite nonnegative thresholds")
    if not MODEL.is_file() or not DATA.is_file():
        parser.error("Run make train and export the ONNX model first (docs/benchmark.md)")
    commits = [
        git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()
        for ref in (args.baseline, args.candidate)
    ]
    with tempfile.TemporaryDirectory() as tmp:
        runtime = ROOT / ".local/native/_deps/onnxruntime-src"
        base = build(commits[0], Path(tmp) / "base", runtime)
        if not runtime.is_dir():
            runtime = base.parent / "_deps/onnxruntime-src"
        candidate = build(commits[1], Path(tmp) / "candidate", runtime)
        before, after = measure([base, candidate], args.trials)

    print(f"### Native inference · {args.trials} trials per revision (median)\n")
    print(
        f"| Metric | Baseline `{commits[0][:8]}` | Candidate `{commits[1][:8]}` | Change | Limit |"
    )
    print("|---|---:|---:|---:|---:|")
    for name, old, new, limit in zip(METRICS, before, after, limits):
        change = (new - old) * 100 / old
        flag = " **Review**" if change > limit else ""
        print(f"| {name} | {old:.3f} | {new:.3f} | {change:+.2f}%{flag} | +{limit:g}% |")


if __name__ == "__main__":
    main()
