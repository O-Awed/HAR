"""Peter's Robust Hierarchical SVM on the shared 310 clean HAR features.

Improvements over the baseline hierarchical SVM:
1. Smooth log floor (LOG_EPS = 0.1) prevents blow-up under noise/offset near -1.
2. Virtual-phone domain randomization during training (per-feature gain/offset + Gaussian noise,
   strictly inside fit()) builds invariance to unseen-device calibration shifts.
3. Broader multi-scale orientation kernel (0.025, 0.08) avoids collapse under gravity-angle drift.
4. Pure NumPy inference with optional compiled C99 (ctypes) acceleration for single-sample speed.
"""
import ctypes
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from src.features import FEATURES_ARRAY, select_features

GATE_COLUMNS = np.r_[3:9, 307:310]
STAGES = ("gate", "movement", "posture")
LOG_EPS = 0.1
ORIENT_SCALES = (0.025, 0.08)
ORIENT_WEIGHT = 0.2
AUG_COPIES = 1
AUG_GAIN_STD = 0.04
AUG_OFFSET_STD = 0.02
AUG_NOISE_STD = 0.015
ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "peter_robust_hier_svm.npz"
C_LIB_PATH = ROOT / "src" / "c" / "hier_svm_infer.so"

_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
_INT_P = ctypes.POINTER(ctypes.c_int)


def _load_c_fn():
    if not C_LIB_PATH.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(C_LIB_PATH))
        fn = lib.predict_hier_svm_one
        fn.restype = ctypes.c_int
        fn.argtypes = [
            _DOUBLE_P, _INT_P, _INT_P, ctypes.c_double,
            _DOUBLE_P, _DOUBLE_P, _DOUBLE_P, _DOUBLE_P, _DOUBLE_P, _DOUBLE_P, _INT_P, ctypes.c_int,
            _DOUBLE_P, _DOUBLE_P, _DOUBLE_P, _DOUBLE_P, _DOUBLE_P, _DOUBLE_P, _INT_P, ctypes.c_int,
            _DOUBLE_P, _DOUBLE_P, _DOUBLE_P, _DOUBLE_P, _DOUBLE_P, _DOUBLE_P, _INT_P, ctypes.c_int,
        ]
        return fn
    except OSError:
        return None


_C_PREDICT_ONE = _load_c_fn()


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
        center=np.ascontiguousarray(center, dtype=np.float64),
        scale=np.ascontiguousarray(scale, dtype=np.float64),
        weight=np.ascontiguousarray(weight, dtype=np.float64),
        vectors=np.ascontiguousarray(data[support], dtype=np.float64),
        coef=np.ascontiguousarray(coef[support], dtype=np.float64),
        bias=np.ascontiguousarray(bias, dtype=np.float64),
        labels=np.ascontiguousarray(labels, dtype=np.int32),
    )


class PeterRobustHierSVM:
    def __init__(self, use_c=True):
        self.use_c = use_c
        self._c_args = None

    def _prepare_c(self):
        if not self.use_c or _C_PREDICT_ONE is None:
            self._c_args = None
            return
        self._feat_i32 = np.ascontiguousarray(FEATURES_ARRAY, dtype=np.int32)
        self._gate_i32 = np.ascontiguousarray(GATE_COLUMNS, dtype=np.int32)
        args = [
            self._feat_i32.ctypes.data_as(_INT_P),
            self._gate_i32.ctypes.data_as(_INT_P),
            float(LOG_EPS),
        ]
        for name in STAGES:
            st = getattr(self, name)
            st.center = np.ascontiguousarray(st.center, dtype=np.float64)
            st.scale = np.ascontiguousarray(st.scale, dtype=np.float64)
            st.weight = np.ascontiguousarray(st.weight, dtype=np.float64)
            st.vectors = np.ascontiguousarray(st.vectors, dtype=np.float64)
            st.coef = np.ascontiguousarray(st.coef, dtype=np.float64)
            st.bias = np.ascontiguousarray(st.bias, dtype=np.float64)
            st.labels = np.ascontiguousarray(st.labels, dtype=np.int32)
            args.extend([
                st.center.ctypes.data_as(_DOUBLE_P),
                st.scale.ctypes.data_as(_DOUBLE_P),
                st.weight.ctypes.data_as(_DOUBLE_P),
                st.vectors.ctypes.data_as(_DOUBLE_P),
                st.coef.ctypes.data_as(_DOUBLE_P),
                st.bias.ctypes.data_as(_DOUBLE_P),
                st.labels.ctypes.data_as(_INT_P),
                int(len(st.vectors)),
            ])
        self._c_args = tuple(args)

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
        self._prepare_c()
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        if (
            self._c_args is not None
            and X_arr.ndim == 2
            and X_arr.shape == (1, 561)
        ):
            row = np.ascontiguousarray(X_arr[0], dtype=np.float64)
            pred = _C_PREDICT_ONE(row.ctypes.data_as(_DOUBLE_P), *self._c_args)
            return np.array([pred], dtype=np.int64)
        X_sel = select_features(X_arr)
        labels = self.gate.predict("gate", X_sel)
        movement, posture = labels == 0, labels == 3
        if np.any(movement):
            labels[movement] = self.movement.predict("movement", X_sel[movement])
        if np.any(posture):
            labels[posture] = self.posture.predict("posture", X_sel[posture])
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
    def load(cls, path=MODEL_PATH, use_c=True):
        model = cls(use_c=use_c)
        with np.load(path, allow_pickle=False) as state:
            for name in STAGES:
                stage = Stage(
                    **{f.name: state[f"{name}_{f.name}"] for f in fields(Stage)}
                )
                setattr(model, name, stage)
        model._prepare_c()
        return model


def build():
    return PeterRobustHierSVM()


def load_model():
    return PeterRobustHierSVM.load(MODEL_PATH)
