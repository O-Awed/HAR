"""LogReg on the 440 device-stable features (drops the 121 drifted columns 15-135)."""
import json
from pathlib import Path
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

KEEP = np.array(json.load(open(Path(__file__).resolve().parents[2] / "configs" / "feature_subset.json"))["keep"])

class ColumnSelect(BaseEstimator, TransformerMixin):
    def __init__(self, keep=None): self.keep = keep
    def fit(self, X, y=None): return self
    def transform(self, X): return X[:, self.keep]

def build():
    return make_pipeline(ColumnSelect(KEEP), StandardScaler(),
                         LogisticRegression(max_iter=3000, random_state=42))
