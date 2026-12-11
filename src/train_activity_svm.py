"""Refit the evaluated HAR classifier on both labeled devices for inference."""
from pathlib import Path

import numpy as np

from .data import load_all
from .pipelines.activity_svm_310 import ActivitySVM


def main():
    data = load_all()
    X = np.concatenate([features for features, _ in data.values()])
    y = np.concatenate([labels for _, labels in data.values()])
    model = ActivitySVM().fit(X, y)
    path = Path(__file__).resolve().parents[1] / "models" / "activity_svm_310.npz"
    model.save(path)
    print(f"Saved model trained on {len(y)} records to {path}")


if __name__ == "__main__":
    main()
