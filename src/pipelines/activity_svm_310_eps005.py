"""Three SVM stages on the team's 310 clean HAR features with log floor eps=5e-2."""
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from src.features import select_features


# Positions within the 310 selected features. The last three channels describe orientation.
GATE_COLUMNS = np.r_[3:9, 307:310]
STAGES = ("gate", "movement", "posture")
LOG_EPS = 5e-2
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "activity_svm_310_eps005.npz"


def log_signal(X):
    # Expand low-energy readings near -1 while bounding sensitivity to small sensor shifts.
    return np.log(np.maximum(1.0 + X, LOG_EPS))


def squared_distances(X, reference):
    if len(X) == 1:
        delta = reference - X
        return np.einsum("ij,ij->i", delta, delta)[None, :]
    left = np.einsum("ij,ij->i", X, X)
    right = np.einsum("ij,ij->i", reference, reference)
    return np.maximum(left[:, None] + right - 2 * (X @ reference.T), 0)


def kernel(name, X, reference):
    if name != "posture":
        return np.exp(-squared_distances(X, reference))
    signal = np.exp(-squared_distances(X[:, :-3], reference[:, :-3]))
    angle_dist = squared_distances(X[:, -3:], reference[:, -3:])
    orientation = (np.exp(-angle_dist / 0.015**2) + np.exp(-angle_dist / 0.05**2)) / 2
    return signal + 0.2 * orientation * (1 + signal)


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


def embed(name, X, center, scale, weight):
    signal = X[:, GATE_COLUMNS] if name == "gate" else X
    z = np.clip((log_signal(signal) - center) / scale, -5, 5) * weight
    if name == "gate":
        return z
    angle_scale = 5 if name == "movement" else 1
    return np.column_stack((z, angle_scale * X[:, -3:]))


def fit_stage(name, X, y):
    from sklearn.svm import SVC

    signal = log_signal(X[:, GATE_COLUMNS] if name == "gate" else X)
    center = signal.mean(axis=0)
    scale = np.maximum(signal.std(axis=0), 1e-9)
    labels = np.unique(y)
    weight = np.ones(signal.shape[1]) / np.sqrt(signal.shape[1])
    if name == "posture":
        z = np.clip((signal - center) / scale, -5, 5)
        separation = 0.1 + np.abs(z[y == 3].mean(axis=0) - z[y == 4].mean(axis=0))
        weight = np.sqrt(0.5 * separation / separation.sum())

    data = embed(name, X, center, scale, weight)
    train = kernel(name, data, data) if name == "posture" else data
    targets = labels[1:] if len(labels) == 2 else labels
    coef = np.zeros((len(y), len(targets)))
    bias = np.empty(len(targets))
    for column, label in enumerate(targets):
        model = (
            SVC(kernel="precomputed", C=15)
            if name == "posture"
            else SVC(kernel="rbf", gamma=1, C=10)
        )
        model.fit(train, y == label)
        coef[model.support_, column] = model.dual_coef_[0]
        bias[column] = model.intercept_[0]
    support = np.any(coef != 0, axis=1)
    return Stage(center, scale, weight, data[support], coef[support], bias, labels)


class ActivitySVM:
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

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            f"{name}_{f.name}": getattr(getattr(self, name), f.name)
            for name in STAGES
            for f in fields(Stage)
        }
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        model = cls()
        with np.load(path, allow_pickle=False) as state:
            for name in STAGES:
                stage = Stage(**{f.name: state[f"{name}_{f.name}"] for f in fields(Stage)})
                setattr(model, name, stage)
        return model


def build():
    return ActivitySVM()


def load_model():
    return ActivitySVM.load(MODEL_PATH)
