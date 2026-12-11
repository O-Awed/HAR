"""Benchmark the leaderboard pipelines. Use --write to save the measurements."""
import argparse
import csv
import importlib
import io
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from infer import predict
from .data import SEED, load_all


BOARD = Path(__file__).resolve().parents[1] / "results" / "leaderboard.csv"
TIMING_COLUMNS = ("fit_s_ab", "predict_ms_per_sample")
SAMPLES_PER_DEVICE = 256
REPEATS = 3


def benchmark(build, X, y, samples):
    model = build()
    with threadpool_limits(limits=1):
        start = perf_counter_ns()
        model.fit(X, y)
        fit_seconds = (perf_counter_ns() - start) / 1e9

        for sample in samples[:16]:
            predict(model, sample)

        elapsed_ns = 0
        for _ in range(REPEATS):
            for sample in samples:
                start = perf_counter_ns()
                predict(model, sample)
                elapsed_ns += perf_counter_ns() - start
    return fit_seconds, elapsed_ns / (len(samples) * REPEATS * 1e6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="update the timing columns in place")
    args = parser.parse_args()

    original = BOARD.read_bytes()
    reader = csv.DictReader(io.StringIO(original.decode("utf-8")))
    columns = list(reader.fieldnames)
    rows = list(reader)
    devices = load_all()
    X = np.concatenate([data for data, _ in devices.values()])
    y = np.concatenate([labels for _, labels in devices.values()])
    rng = np.random.default_rng(SEED)
    samples = np.concatenate([
        data[rng.choice(len(data), SAMPLES_PER_DEVICE, replace=False)]
        for data, _ in devices.values()
    ])
    rng.shuffle(samples)

    print(f"{'Model':<24} {'Fit A+B (s)':>12} {'Predict (ms/sample)':>21}", flush=True)
    for row in rows:
        name = row["module"]
        fit_s, predict_ms = benchmark(importlib.import_module(name).build, X, y, samples)
        row["fit_s_ab"] = f"{fit_s:.3f}"
        row["predict_ms_per_sample"] = f"{predict_ms:.4f}"
        print(f"{name.split('.')[-1]:<24} {fit_s:>12.3f} {predict_ms:>21.4f}", flush=True)

    if args.write:
        columns.extend(col for col in TIMING_COLUMNS if col not in columns)
        with tempfile.TemporaryDirectory(dir=BOARD.parent) as tmp:
            path = Path(tmp) / BOARD.name
            with path.open("w", newline="", encoding="utf-8") as out:
                writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            if BOARD.read_bytes() != original:
                raise RuntimeError("Leaderboard changed during the benchmark. Rerun to update it.")
            path.replace(BOARD)


if __name__ == "__main__":
    main()
