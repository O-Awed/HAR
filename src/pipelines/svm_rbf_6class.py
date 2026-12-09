"""RBF-kernel SVM for six-class prediction using the stable feature subset."""
import json
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

KEEP = np.array(
    json.loads(
        (Path(__file__).resolve().parents[2] / "configs" / "feature_subset.json").read_text()
    )["keep"]
)


class FeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, indices):
        self.indices = indices

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[:, self.indices]


def build():
    return make_pipeline(
        FeatureSelector(KEEP),
        StandardScaler(),
        SVC(kernel="rbf", C=1.0, gamma="scale"),
    )
