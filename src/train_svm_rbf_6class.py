"""Fit the six-class RBF SVM on both training devices and save its inference artifact."""
from pathlib import Path

import joblib
import numpy as np

from .data import load_all
from .pipelines.svm_rbf_6class import build


def main():
    data = load_all()
    X = np.vstack([data["A"][0], data["B"][0]])
    y = np.concatenate([data["A"][1], data["B"][1]])

    model = build().fit(X, y)
    artifact = Path(__file__).resolve().parents[1] / "models" / "svm_rbf_6class.joblib"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact)
    print(f"saved {artifact} using {len(y)} training samples")


if __name__ == "__main__":
    main()
