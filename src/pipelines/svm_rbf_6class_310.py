"""Six-class RBF SVM using the shared 310-feature input."""
from pathlib import Path

import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from src.features import select_features


MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "svm_rbf_6class_310.joblib"


def build():
    return make_pipeline(
        FunctionTransformer(select_features, validate=False),
        StandardScaler(),
        SVC(kernel="rbf", C=1.0, gamma="scale"),
    )


def load_model():
    return joblib.load(MODEL_PATH)
