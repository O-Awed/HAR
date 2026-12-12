"""Peter's Robust Hierarchical SVM on the shared 310 clean HAR features.

Improvements over the baseline hierarchical SVM:
1. Smooth log floor (LOG_EPS = 0.1) prevents blow-up under noise/offset near -1.
2. Virtual-phone domain randomization during training (per-feature gain/offset + Gaussian noise,
   strictly inside fit()) builds invariance to unseen-device calibration shifts.
3. Broader multi-scale orientation kernel (0.025, 0.08) avoids collapse under gravity-angle drift.
4. Pure NumPy inference (no sklearn/PyTorch needed at test time) with float64 support vectors.
"""
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from src.features import select_features

GATE_COLUMNS = np.r_[3:9, 307:310]
STAGES = ("gate", "movement", "posture")
LOG_EPS = 0.1
ORIENT_SCALES = (0.025, 0.08)
ORIENT_WEIGHT = 0.2
AUG_COPIES = 1
AUG_GAIN_STD = 0.04
AUG_OFFSET_STD = 0.02
AUG_NOISE_STD = 0.015
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "peter_robust_hier_svm.npz"


def log_signal(X):
    return np.log(np.maximum(1.0 + X, LOG_EPS))


def squared_distances(X, reference):
    if len(X) == 1:
        delta = reference - X
        return np.einsum("ij,ij->i", delta, delta)[None, :]
    left = np.einsum("ij,ij->i", X, X)
    right = np.einsum("ij,ij->i", reference, reference)
    return np.maximum(left[:, None] + right - 2.0 * (X @ reference.T), 0.0)


def kernel(name, X, reference):
    if name != "posture":
        return np.exp(-squared_distances(X, reference))
    signal = np.exp(-squared_distances(X[:, :-3], reference[:, :-3]))
    angle_dist = squared_distances(X[:, -3:], reference[:, -3:])
    orientation = sum(
        np.exp(-angle_dist / (scale ** 2)) for scale in ORIENT_SCALES
    ) / len(ORIENT_SCALES)
    return signal + ORIENT_WEIGHT * orientation * (1.0 + signal)


def embed(name, X, center, scale, weight):
    signal = X[:, GATE_COLUMNS] if name == "gate" else X
    z = np.clip((log_signal(signal) - center) / scale, -5.0, 5.0) * weight
    if name == "gate":
        return z
    angle_scale = 4.0 if name == "movement" else 1.0
    return np.column_stack((z, angle_scale * X[:, -3:]))


def augment_virtual_phones(X, y, seed=42):
    """Synthesize virtual-phone copies with mild gain, offset, and sensor noise."""
    if AUG_COPIES <= 0:
        return X, y
    rng = np.random.default_rng(seed)
    parts_X, parts_y = [X], [y]
    for _ in range(AUG_COPIES):
        gain = rng.normal(1.0, AUG_GAIN_STD, X.shape[1])
        offset = rng.normal(0.0, AUG_OFFSET_STD, X.shape[1])
        noise = rng.normal(0.0, AUG_NOISE_STD, X.shape)
        parts_X.append(X * gain + offset + noise)
        parts_y.append(y)
    return np.vstack(parts_X), np.concatenate(parts_y)


@dataclass
class Stage:
    center: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    vectors: np.ndarray
    coef: np.ndarray
    bias: np.ndarray
    labels: np.ndarray

    def predict(self, name, X):
        data = embed(name, X, self.center, self.scale, self.weight)
        scores = kernel(name, data, self.vectors) @ self.coef + self.bias
        if len(self.labels) == 2:
            return self.labels[(scores[:, 0] > 0).astype(int)]
        return self.labels[np.argmax(scores, axis=1)]


def fit_stage(name, X, y):
    from sklearn.svm import SVC

    Xa, ya = augment_virtual_phones(X, y, seed=42)
    signal = log_signal(Xa[:, GATE_COLUMNS] if name == "gate" else Xa)
    center = signal.mean(axis=0)
    scale = np.maximum(signal.std(axis=0), 1e-9)
    labels = np.unique(ya)
    weight = np.ones(signal.shape[1]) / np.sqrt(signal.shape[1])
    if name == "posture":
        z = np.clip((signal - center) / scale, -5.0, 5.0)
        separation = 0.1 + np.abs(z[ya == 3].mean(axis=0) - z[ya == 4].mean(axis=0))
        weight = np.sqrt(0.5 * separation / separation.sum())

    data = embed(name, Xa, center, scale, weight)
    train = kernel(name, data, data) if name == "posture" else data
    targets = labels[1:] if len(labels) == 2 else labels
    coef = np.zeros((len(ya), len(targets)))
    bias = np.empty(len(targets))
    for column, label in enumerate(targets):
        model = (
            SVC(kernel="precomputed", C=12.0)
            if name == "posture"
            else SVC(kernel="rbf", gamma=1.0, C=10.0)
        )
        model.fit(train, ya == label)
        coef[model.support_, column] = model.dual_coef_[0]
        bias[column] = model.intercept_[0]
    support = np.any(coef != 0, axis=1)
    return Stage(
        center=center,
        scale=scale,
        weight=weight,
        vectors=data[support],
        coef=coef[support],
        bias=bias,
        labels=labels,
    )


class PeterRobustHierSVM:
    def fit(self, X, y):
        X = select_features(X)
        y = np.asarray(y)
        if not np.array_equal(np.unique(y), np.arange(6)):
            raise ValueError("Training requires all six activity classes")
        movement = y < 3
        posture = np.isin(y, [3, 4])
        groups = np.where(movement, 0, np.where(posture, 3, 5))
        self.gate = fit_stage("gate", X, groups)
        self.movement = fit_stage("movement", X[movement], y[movement])
        self.posture = fit_stage("posture", X[posture], y[posture])
        return self

    def predict(self, X):
        X = select_features(X)
        labels = self.gate.predict("gate", X)
        movement, posture = labels == 0, labels == 3
        if np.any(movement):
            labels[movement] = self.movement.predict("movement", X[movement])
        if np.any(posture):
            labels[posture] = self.posture.predict("posture", X[posture])
        return labels

    def save(self, path=MODEL_PATH):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            f"{name}_{f.name}": getattr(getattr(self, name), f.name)
            for name in STAGES
            for f in fields(Stage)
        }
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path=MODEL_PATH):
        model = cls()
        with np.load(path, allow_pickle=False) as state:
            for name in STAGES:
                stage = Stage(
                    **{f.name: state[f"{name}_{f.name}"] for f in fields(Stage)}
                )
                setattr(model, name, stage)
        return model


def build():
    return PeterRobustHierSVM()


def load_model():
    return PeterRobustHierSVM.load(MODEL_PATH)
