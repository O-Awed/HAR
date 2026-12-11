"""Predict HAR activity labels for numerically ordered, single-record CSV files."""
import argparse
import pickle
import time
from pathlib import Path
import numpy as np
from src.pipelines.activity_svm_310 import ActivitySVM

N_FEATURES = 561

def read_sample(path):
    """Row of 561 features; tolerates an optional header row and extra trailing (label) columns."""
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if parts[:3] == ["0", "1", "2"] and parts == [str(i) for i in range(len(parts))] \
                    or parts[-1] == "target":
                continue  # header with numeric/'target' column names
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                continue  # header
            return np.asarray(vals[:N_FEATURES], dtype=np.float64)
    raise ValueError(f"no data in {path}")

MODEL_DIR = Path(__file__).resolve().parent / "models"

def load_model(name="svm"):
    if name == "svm":
        return ActivitySVM.load(MODEL_DIR / "activity_svm_310.npz")
    if name == "hgb":
        with (MODEL_DIR / "hgb_310.pkl").open("rb") as f:
            return pickle.load(f)
    raise ValueError(f"Unknown model {name!r}")

def predict(model, x):
    return int(model.predict(x.reshape(1, -1))[0])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", nargs="?", type=Path, default=Path("data"))
    parser.add_argument("--model", choices=("svm", "hgb"), default="svm")
    args = parser.parse_args()
    data_dir = args.data_dir
    files = sorted((p for p in data_dir.glob("*.csv") if p.stem.isdigit()), key=lambda p: int(p.stem))
    model = load_model(args.model)
    preds, times = [], []
    for p in files:
        x = read_sample(p)
        t0 = time.perf_counter()
        preds.append(predict(model, x))
        times.append(time.perf_counter() - t0)
    with open("results.txt", "w") as f:
        f.write("\n".join(map(str, preds)) + ("\n" if preds else ""))
    with open("time.txt", "w") as f:
        f.write("\n".join(f"{t:.3f}" for t in times) + ("\n" if times else ""))

if __name__ == "__main__":
    main()
