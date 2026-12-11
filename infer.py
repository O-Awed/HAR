"""Inference scaffold: implement load_model() and predict() for your candidate model."""
import sys, time
from pathlib import Path
import numpy as np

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

MODEL_PATH = Path(__file__).resolve().parent / "models" / "hgb_310.pkl"

def load_model():
    # HistGradientBoosting on the 310 clean features, trained on Device_A + Device_B
    # (see src/pipelines/hgb_310.py and models/hgb_310.meta.json). The pickle holds the
    # whole pipeline, so feature selection happens inside predict.
    import pickle
    sys.path.insert(0, str(MODEL_PATH.parents[1]))  # so the pickle can import src.pipelines
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

def predict(model, x):
    return int(model.predict(x.reshape(1, -1))[0])

def main():
    data_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    files = sorted((p for p in data_dir.glob("*.csv") if p.stem.isdigit()), key=lambda p: int(p.stem))
    model = load_model()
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
