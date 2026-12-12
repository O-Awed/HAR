"""Refit Peter's Robust Hierarchical SVM on both labeled devices for inference."""
import numpy as np

from .data import load_all
from .pipelines.peter_robust_hier_svm import MODEL_PATH, PeterRobustHierSVM


def main():
    data = load_all()
    X = np.concatenate([features for features, _ in data.values()])
    y = np.concatenate([labels for _, labels in data.values()])
    model = PeterRobustHierSVM().fit(X, y)
    model.save(MODEL_PATH)
    print(f"Saved model trained on {len(y)} records to {MODEL_PATH}")


if __name__ == "__main__":
    main()
