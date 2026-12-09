"""Usage: python infer.py /path/to/data -> writes results.txt and time.txt."""
import sys, time
from pathlib import Path
import joblib
import numpy as np

N_FEATURES = 561
MODEL = Path(__file__).resolve().parent / "models" / "svm_rbf_6class.joblib"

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

def load_model():
    return joblib.load(MODEL)

def predict(model, x):
    label = int(model.predict(x.reshape(1, -1))[0])
    if not 0 <= label <= 5:
        raise ValueError(f"model predicted invalid class label: {label}")
    return label

def main():
    data_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    files = sorted((p for p in data_dir.glob("*.csv") if p.stem.isdigit()), key=lambda p: int(p.stem))
    model = load_model()
    predict(model, np.zeros(N_FEATURES))  # warm-up, untimed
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
