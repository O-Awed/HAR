"""Robustness + latency check on top of the frozen LODO judge.
Train on one device, test on the other after perturbing the TEST features (all 561 cols).
Scenarios: clean, noise sigma=0.02, device-like shift (fixed per-feature gain~N(1,.1), offset~N(0,.05),
mean of 3 seeds), constant offset +0.05, and per-sample latency (batch of 1).
Usage: python -m src.robustness_eval module1 module2 ..."""
import importlib, sys, time, json
import numpy as np
from sklearn.metrics import accuracy_score
from .data import load_all

def scenarios(X, seed):
    r = np.random.default_rng(seed)
    d = X.shape[1]
    yield "clean", X
    yield "noise0.02", X + r.normal(0, 0.02, X.shape)
    yield "shift", X * r.normal(1, 0.1, d) + r.normal(0, 0.05, d)
    yield "offset+0.05", X + 0.05

def main(mods):
    data = load_all(); out = {}
    for mod in mods:
        build = importlib.import_module(f"src.pipelines.{mod}").build
        acc = {}; lat = []
        for tr, te in (("A", "B"), ("B", "A")):
            Xtr, ytr = data[tr]; Xte, yte = data[te]
            t = time.time(); m = build().fit(Xtr, ytr); fit_s = time.time() - t
            for seed in range(3):
                for name, Xp in scenarios(Xte, seed):
                    if name == "clean" and seed: continue
                    acc.setdefault(name, []).append(accuracy_score(yte, m.predict(Xp)))
            if tr == "A":
                m.predict(Xte[:1])
                t = time.perf_counter()
                for i in range(200): m.predict(Xte[i:i+1])
                lat.append((time.perf_counter() - t) / 200 * 1000)
        out[mod] = {k: round(100 * float(np.mean(v)), 2) for k, v in acc.items()}
        out[mod]["ms_per_sample"] = round(lat[0], 3)
        print(mod, out[mod], flush=True)
    return out

if __name__ == "__main__":
    json.dump(main(sys.argv[1:]), open("results/robustness.json", "w"), indent=1)
