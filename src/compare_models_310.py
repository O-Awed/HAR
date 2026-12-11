"""Compare candidate classifiers on the 310 clean features (idx 0-14, 266-560)
with strict cross-device evaluation: train A -> test B and train B -> test A.
Hyperparameters are tuned only on the training device (inner 5-fold CV), never on the test device.
Usage: python -m src.compare_models_310   (writes results/model_comparison_310.csv)"""
import time, csv
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
from .data import load_all, SEED

FEATURES = list(range(0, 15)) + list(range(266, 561))  # 310 clean features
ROOT = Path(__file__).resolve().parents[1]
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)

def tuned(est, grid):
    return GridSearchCV(est, grid, cv=CV, scoring="accuracy", n_jobs=-1)

CANDIDATES = {
    "LogReg": lambda: tuned(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                            {"logisticregression__C": [0.01, 0.1, 1, 10]}),
    "LinearSVC": lambda: tuned(make_pipeline(StandardScaler(), LinearSVC(max_iter=20000)),
                               {"linearsvc__C": [0.001, 0.01, 0.1, 1]}),
    "LDA": lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    "SVM-RBF": lambda: tuned(make_pipeline(StandardScaler(), SVC(kernel="rbf")),
                             {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 1e-3, 3e-4]}),
    "kNN": lambda: tuned(make_pipeline(StandardScaler(), KNeighborsClassifier()),
                         {"kneighborsclassifier__n_neighbors": [5, 11, 21]}),
    "RandomForest": lambda: RandomForestClassifier(500, n_jobs=-1, random_state=SEED),
    "ExtraTrees": lambda: ExtraTreesClassifier(500, n_jobs=-1, random_state=SEED),
    "HistGB": lambda: HistGradientBoostingClassifier(random_state=SEED),
    "MLP": lambda: make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-2, max_iter=500,
                                                                 early_stopping=True, random_state=SEED)),
}

def main():
    data = load_all()
    rows = []
    for name, build in CANDIDATES.items():
        r = {"model": name}
        for tr, te in (("A", "B"), ("B", "A")):
            Xtr, ytr = data[tr][0][:, FEATURES], data[tr][1]
            Xte, yte = data[te][0][:, FEATURES], data[te][1]
            m = build(); t = time.time(); m.fit(Xtr, ytr); fit_t = time.time() - t
            p = m.predict(Xte)
            r[f"{tr}->{te}_acc"] = accuracy_score(yte, p)
            r[f"{tr}->{te}_f1"] = f1_score(yte, p, average="macro")
            r[f"{tr}->{te}_params"] = getattr(m, "best_params_", "")
            r[f"{tr}->{te}_fit_s"] = fit_t
        r["mean_acc"] = (r["A->B_acc"] + r["B->A_acc"]) / 2
        r["mean_f1"] = (r["A->B_f1"] + r["B->A_f1"]) / 2
        print(f"{name:13s} A->B acc={r['A->B_acc']:.4f} f1={r['A->B_f1']:.4f} | "
              f"B->A acc={r['B->A_acc']:.4f} f1={r['B->A_f1']:.4f} | mean={r['mean_acc']:.4f} "
              f"{r['A->B_params']} {r['B->A_params']}", flush=True)
        rows.append(r)
    out = ROOT / "results" / "model_comparison_310.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)

if __name__ == "__main__":
    main()
