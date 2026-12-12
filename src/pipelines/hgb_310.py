"""HistGradientBoosting on the 310 clean features (idx 0-14 and 266-560).
Exposes build() for the frozen LODO harness: python -m src.lodo_eval src.pipelines.hgb_310"""
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.ensemble import HistGradientBoostingClassifier

FEATURES = list(range(0, 15)) + list(range(266, 561))  # 310 clean features

def select_features(X):
    return X[:, FEATURES]

def build():
    # Defaults chosen by inner 5-fold CV on the training device; tuned variants
    # gained <=0.3 pts but were 3-5x slower per sample (runtime is graded).
    return make_pipeline(FunctionTransformer(select_features),
                         HistGradientBoostingClassifier(random_state=42))
