"""Fit the six-class RBF SVM on both devices using the shared 310 features."""
from pathlib import Path

import joblib
import numpy as np

from .data import load_all
from .features import select_features
from .pipelines.svm_rbf_6class_310 import build, MODEL_PATH


def main():
    data = load_all()
    X = np.vstack([data["A"][0], data["B"][0]])
    y = np.concatenate([data["A"][1], data["B"][1]])

    model = build().fit(select_features(X), y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"saved {MODEL_PATH} using {len(y)} training samples")


if __name__ == "__main__":
    main()
