"""Cross-device evaluation of the chosen model (src.pipelines.hgb_310) and final training.
- Train A -> test B and train B -> test A: accuracy, macro-F1, per-class report, confusion matrices.
- Then fits on A+B and saves models/hgb_310.pkl (expects the full 561-column row as input).
Usage: python -m src.train_final_310"""
import json, pickle, platform, time
from pathlib import Path
import numpy as np, sklearn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from .data import load_all, SEED
from .pipelines.hgb_310 import build, FEATURES

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Laying"]

def plot_cms(cms, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (k, cm) in zip(axes, cms.items()):
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(6), NAMES, rotation=35, ha="right"); ax.set_yticks(range(6), NAMES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Train {k[0]} → test {k[-1]}")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def main():
    np.random.seed(SEED)
    data = load_all(); out = {}; cms = {}; lines = []
    for tr, te in (("A", "B"), ("B", "A")):
        (Xtr, ytr), (Xte, yte) = data[tr], data[te]
        m = build().fit(Xtr, ytr); p = m.predict(Xte)
        cm = confusion_matrix(yte, p, labels=range(6)); key = f"{tr}->{te}"; cms[key] = cm
        out[key] = dict(accuracy=accuracy_score(yte, p), macro_f1=f1_score(yte, p, average="macro"),
                        per_class_f1=dict(zip(NAMES, f1_score(yte, p, average=None).round(4).tolist())),
                        confusion_matrix=cm.tolist())
        lines += [f"## Train {tr} -> test {te}",
                  f"accuracy = {out[key]['accuracy']:.4f}   macro-F1 = {out[key]['macro_f1']:.4f}", "",
                  "Confusion matrix (rows = true, cols = predicted; order " + ", ".join(NAMES) + ")",
                  np.array2string(cm), "", classification_report(yte, p, target_names=NAMES, digits=4), ""]
    out["mean"] = dict(accuracy=np.mean([out[k]["accuracy"] for k in cms]),
                       macro_f1=np.mean([out[k]["macro_f1"] for k in cms]))
    lines.insert(0, f"# hgb_310 cross-device results\nmean accuracy = {out['mean']['accuracy']:.4f}   "
                    f"mean macro-F1 = {out['mean']['macro_f1']:.4f}\n")
    res = ROOT / "results"
    (res / "cross_device_hgb_310.json").write_text(json.dumps(out, indent=2))
    (res / "cross_device_hgb_310.txt").write_text("\n".join(lines))
    plot_cms(cms, res / "confusion_hgb_310.png")
    print("\n".join(lines))

    # Final model on both devices
    X = np.vstack([data["A"][0], data["B"][0]]); y = np.concatenate([data["A"][1], data["B"][1]])
    model = build().fit(X, y)
    t = time.perf_counter(); [model.predict(X[i:i + 1]) for i in range(200)]
    ms = (time.perf_counter() - t) / 200 * 1000
    meta = dict(model="HistGradientBoostingClassifier(random_state=42) on 310 features",
                features=FEATURES, input="full 561-feature row; feature selection is inside the pipeline",
                trained_on="Device_A + Device_B", n_samples=int(len(y)),
                sklearn_version=sklearn.__version__, numpy_version=np.__version__,
                python_version=platform.python_version(), predict_ms_per_sample=round(ms, 2))
    with open(ROOT / "models" / "hgb_310.pkl", "wb") as f:
        pickle.dump(model, f)
    (ROOT / "models" / "hgb_310.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "features"}, indent=2))

if __name__ == "__main__":
    main()
