"""Frozen judge: strict Leave-One-Device-Out CV.
Usage: python -m src.lodo_eval src.pipelines.your_model [--log results/leaderboard.csv --owner NAME --desc "..."]
A pipeline module must expose build() -> object with fit(X, y) and predict(X).
A fresh pipeline is built per fold, so all scalers/selectors fit on train only."""
import argparse, importlib, csv, time, random
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from .data import load_all, SEED

SITTING, STANDING = 3, 4

def sit_stand_f1(y, p):
    return f1_score(y, p, labels=[SITTING, STANDING], average="macro")

def evaluate(build, verbose=True):
    random.seed(SEED); np.random.seed(SEED)
    data = load_all()
    res = {}
    for tr, te in (("A", "B"), ("B", "A")):
        Xtr, ytr = data[tr]; Xte, yte = data[te]
        m = build(); m.fit(Xtr, ytr); p = m.predict(Xte)
        res[f"{tr}->{te}"] = dict(acc=accuracy_score(yte, p), ssf1=sit_stand_f1(yte, p),
                                   cm=confusion_matrix(yte, p, labels=range(6)))
        if verbose:
            print(f"{tr}->{te}: acc={res[f'{tr}->{te}']['acc']:.4f} sit/stand F1={res[f'{tr}->{te}']['ssf1']:.4f}")
            print(res[f"{tr}->{te}"]["cm"])
    a, b = res["A->B"], res["B->A"]
    out = dict(ab=a["acc"], ba=b["acc"], mean=(a["acc"]+b["acc"])/2,
               worst=min(a["acc"], b["acc"]), ssf1=(a["ssf1"]+b["ssf1"])/2)
    if verbose:
        print(f"MEAN={out['mean']:.4f} WORST={out['worst']:.4f} SitStandF1={out['ssf1']:.4f}")
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("module"); ap.add_argument("--log"); ap.add_argument("--owner", default="")
    ap.add_argument("--desc", default="")
    a = ap.parse_args()
    t = time.time()
    r = evaluate(importlib.import_module(a.module).build)
    if a.log:
        row = dict(module=a.module, owner=a.owner, desc=a.desc,
                   A_to_B=f"{r['ab']*100:.2f}", B_to_A=f"{r['ba']*100:.2f}",
                   mean=f"{r['mean']*100:.2f}", worst=f"{r['worst']*100:.2f}",
                   sit_stand_f1=f"{r['ssf1']:.4f}")
        with open(a.log, "a+", newline="", encoding="utf-8") as f:
            f.seek(0)
            columns = next(csv.reader(f), None)
            w = csv.DictWriter(f, fieldnames=columns or list(row), lineterminator="\n")
            if not columns:
                w.writeheader()
            w.writerow(row)
    print(f"({time.time()-t:.1f}s)")
