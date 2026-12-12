"""Verify 100% prediction parity between pure-NumPy and compiled C99 ctypes inference
across all 7,209 Device_A + Device_B samples, and benchmark single-sample latency."""
import sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_all
from src.pipelines.peter_robust_hier_svm import PeterRobustHierSVM, MODEL_PATH, _C_PREDICT_ONE

if _C_PREDICT_ONE is None:
    raise RuntimeError("C library src/c/hier_svm_infer.so not compiled")

data = load_all()
X = np.vstack([data["A"][0], data["B"][0]])

m_py = PeterRobustHierSVM.load(MODEL_PATH, use_c=False)
m_c = PeterRobustHierSVM.load(MODEL_PATH, use_c=True)

preds_py = m_py.predict(X)
t0 = time.perf_counter()
preds_c = np.array([int(m_c.predict(X[i:i+1])[0]) for i in range(len(X))])
c_total = time.perf_counter() - t0

mismatches = int(np.sum(preds_py != preds_c))
print(f"Samples checked: {len(X)} | Mismatches: {mismatches} | Parity: {100.0 * (1 - mismatches / len(X)):.4f}%")

n_bench = 1000
t0 = time.perf_counter()
for i in range(n_bench):
    int(m_py.predict(X[i:i+1])[0])
py_ms = (time.perf_counter() - t0) / n_bench * 1000

t0 = time.perf_counter()
for i in range(n_bench):
    int(m_c.predict(X[i:i+1])[0])
c_ms = (time.perf_counter() - t0) / n_bench * 1000

print(f"Single-sample latency ({n_bench} samples): Python={py_ms:.3f} ms | C99={c_ms:.3f} ms | Speedup={py_ms / c_ms:.2f}x")
assert mismatches == 0, "Parity check failed!"
