import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "feature_subset.json"


def load_feature_indices():
    config = json.loads(CONFIG.read_text())
    indices = config["keep"]
    if len(indices) != len(set(indices)):
        raise ValueError("feature_subset.json contains duplicate feature indices")
    if any(not isinstance(i, int) or i < 0 or i >= 561 for i in indices):
        raise ValueError("feature_subset.json contains an invalid feature index")
    return indices


FEATURES = load_feature_indices()
FEATURES_ARRAY = np.asarray(FEATURES, dtype=int)


def select_features(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 561:
        raise ValueError("Expected one row of 561 features per sample")
    return X[:, FEATURES_ARRAY]
