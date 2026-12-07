"""Fit the v1a pipeline on Device_A + Device_B and export a numpy-only artifact to models/model.pkl.
The artifact is a dict {keep, mean, scale, coef, intercept}; infer.py needs only numpy."""
import pickle
from pathlib import Path
import numpy as np
from .data import load_all
from .pipelines.lr_stable import build, KEEP

def main():
    d = load_all()
    X = np.vstack([d["A"][0], d["B"][0]]); y = np.concatenate([d["A"][1], d["B"][1]])
    m = build().fit(X, y)
    sc, lr = m.steps[1][1], m.steps[2][1]
    art = dict(keep=KEEP, mean=sc.mean_, scale=sc.scale_, coef=lr.coef_, intercept=lr.intercept_,
               classes=lr.classes_)
    out = Path(__file__).resolve().parents[1] / "models" / "model.pkl"
    pickle.dump(art, open(out, "wb"))
    print("saved", out, "train acc", m.score(X, y))

if __name__ == "__main__":
    main()
