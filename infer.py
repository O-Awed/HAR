"""Run a branch-provided HAR model on numbered single-record CSV files."""
import argparse
import csv
import importlib
import os
import time
from pathlib import Path

import numpy as np


N_FEATURES = 561
N_CLASSES = 6


def read_sample(path):
    with path.open(newline="") as stream:
        for row in csv.reader(stream):
            if not row or all(not value.strip() for value in row):
                continue
            row = [value.strip() for value in row]
            if row[:N_FEATURES] == [str(index) for index in range(N_FEATURES)]:
                continue
            try:
                values = [float(value) for value in row]
            except ValueError:
                continue
            if len(values) < N_FEATURES:
                raise ValueError(
                    f"{path} has {len(values)} values; expected at least {N_FEATURES}"
                )
            return np.asarray(values[:N_FEATURES], dtype=np.float64)
    raise ValueError(f"no data in {path}")


def load_model(module_name):
    module = importlib.import_module(module_name)
    loader = getattr(module, "load_model", None)
    if not callable(loader):
        raise AttributeError(f"{module_name} must define load_model()")
    model = loader()
    if not callable(getattr(model, "predict", None)):
        raise TypeError(f"{module_name}.load_model() must return an object with predict()")
    return model


def predict(model, sample):
    prediction = model.predict(sample.reshape(1, -1))
    if len(prediction) != 1:
        raise ValueError("model must return exactly one prediction per sample")
    label = int(prediction[0])
    if not 0 <= label < N_CLASSES:
        raise ValueError(f"model returned invalid activity label {label}; expected 0-5")
    return label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-module",
        default=os.environ.get("HAR_MODEL_MODULE", "src.pipelines.peter_robust_hier_svm"),
        help="module that defines load_model()",
    )
    parser.add_argument("data_dir_pos", nargs="?", type=Path, help="evaluation data directory (python infer.py /path/to/data)")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.data_dir is None:
        args.data_dir = args.data_dir_pos if args.data_dir_pos is not None else Path("/data")
    if args.output_dir is None:
        args.output_dir = Path(".") if args.data_dir_pos is not None else Path("/out")

    files = sorted(
        (path for path in args.data_dir.glob("*.csv") if path.stem.isdigit()),
        key=lambda path: int(path.stem),
    )
    if not files:
        raise FileNotFoundError(f"no numbered CSV samples found in {args.data_dir}")

    model = load_model(args.model_module)
    predictions = []
    durations = []
    for path in files:
        sample = read_sample(path)
        start = time.perf_counter()
        predictions.append(predict(model, sample))
        durations.append(time.perf_counter() - start)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.txt").write_text(
        "\n".join(map(str, predictions)) + "\n"
    )
    (args.output_dir / "time.txt").write_text(
        "\n".join(f"{duration:.3f}" for duration in durations) + "\n"
    )


if __name__ == "__main__":
    main()
