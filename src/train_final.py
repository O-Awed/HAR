"""Refit the final hierarchical SVM (log floor 0.1) on Device_A + Device_B and save models/hier_svm_final.npz."""
import numpy as np
from .data import load_all
from .pipelines.hier_svm_final import ActivitySVM, MODEL_PATH

def main():
    data = load_all()
    X = np.concatenate([f for f, _ in data.values()]); y = np.concatenate([l for _, l in data.values()])
    ActivitySVM().fit(X, y).save(MODEL_PATH)
    print(f"Saved model trained on {len(y)} records to {MODEL_PATH}")

if __name__ == "__main__":
    main()
