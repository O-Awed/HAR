"""PyTorch MLP with per-sample feature domain randomization."""
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from ..data import SEED
from ..features import FEATURES_ARRAY, select_features

N_FEATURES = 561
N_CLASSES = 6
N_MODEL_FEATURES = len(FEATURES_ARRAY)
MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "mlp_domain_randomization.pt"
)
HIDDEN_SIZES = (512, 256, 256)
BATCH_SIZE = 128
EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
GAIN_STD = 0.1
OFFSET_STD = 0.05


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        input_size = N_MODEL_FEATURES
        for hidden_size in HIDDEN_SIZES:
            layers.extend(
                (
                    nn.Linear(input_size, hidden_size),
                    nn.BatchNorm1d(hidden_size),
                    nn.ReLU(),
                    nn.Dropout(DROPOUT),
                )
            )
            input_size = hidden_size
        layers.append(nn.Linear(input_size, N_CLASSES))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class DomainRandomizedMLP:
    """Estimator accepting the raw 561-feature arrays used by the LODO harness."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.network = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.array(y, dtype=np.int64, copy=True)
        if X.ndim != 2 or X.shape[1] != N_FEATURES:
            raise ValueError(f"Expected a 2D array with {N_FEATURES} features")
        if len(X) != len(y) or y.ndim != 1:
            raise ValueError("X and y must contain the same number of samples")
        if len(X) < 2:
            raise ValueError("At least two training samples are required")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite feature values")
        if np.any((y < 0) | (y >= N_CLASSES)):
            raise ValueError(f"Labels must be integers in [0, {N_CLASSES - 1}]")

        X = select_features(X)
        X = self.scaler.fit_transform(X).astype(np.float32, copy=False)
        features = torch.from_numpy(X)
        labels = torch.from_numpy(y)

        torch.manual_seed(SEED)
        generator = torch.Generator().manual_seed(SEED)
        self.network = _MLP()
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )
        loss_fn = nn.CrossEntropyLoss()

        self.network.train()
        for _ in range(EPOCHS):
            indices = torch.randperm(len(features), generator=generator)
            batches = list(indices.split(BATCH_SIZE))
            if len(batches) > 1 and len(batches[-1]) == 1:
                batches[-2] = torch.cat((batches[-2], batches[-1]))
                batches.pop()
            for batch_indices in batches:
                batch_features = features[batch_indices]
                batch_labels = labels[batch_indices]
                gains = torch.randn_like(batch_features).mul_(GAIN_STD).add_(1.0)
                offsets = torch.randn_like(batch_features).mul_(OFFSET_STD)
                augmented = batch_features * gains + offsets

                optimizer.zero_grad()
                loss = loss_fn(self.network(augmented), batch_labels)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, X):
        if self.network is None:
            raise RuntimeError("The MLP must be fitted before calling predict")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != N_FEATURES:
            raise ValueError(f"Expected a 2D array with {N_FEATURES} features")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite feature values")

        X = select_features(X)
        features = self.scaler.transform(X).astype(np.float32, copy=False)
        self.network.eval()
        with torch.inference_mode():
            logits = self.network(torch.from_numpy(features))
        return logits.argmax(dim=1).cpu().numpy()


def build():
    """Return an unfitted estimator compatible with ``src.lodo_eval``."""
    return DomainRandomizedMLP()


def save_model(model, path=MODEL_PATH):
    """Save a fitted estimator for use by the competition inference runner."""
    if model.network is None or not hasattr(model.scaler, "mean_"):
        raise RuntimeError("The MLP must be fitted before it can be saved")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "feature_indices": torch.as_tensor(FEATURES_ARRAY.copy()),
            "scaler_mean": torch.as_tensor(model.scaler.mean_.copy()),
            "scaler_scale": torch.as_tensor(model.scaler.scale_.copy()),
            "scaler_var": torch.as_tensor(model.scaler.var_.copy()),
            "n_samples_seen": torch.as_tensor(model.scaler.n_samples_seen_),
            "state_dict": model.network.state_dict(),
        },
        path,
    )


def load_model(path=MODEL_PATH):
    """Load a fitted model artifact for raw-561-feature inference."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at {path}; run "
            "`python -m src.train_mlp_domain_randomization` first"
        )

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format_version"] != 1:
        raise ValueError("Unsupported MLP model artifact format")
    expected_indices = torch.as_tensor(FEATURES_ARRAY.copy())
    if not torch.equal(checkpoint["feature_indices"], expected_indices):
        raise ValueError("Model artifact feature indices do not match this pipeline")

    model = build()
    model.network = _MLP()
    model.network.load_state_dict(checkpoint["state_dict"])
    model.network.eval()
    model.scaler.mean_ = checkpoint["scaler_mean"].numpy()
    model.scaler.scale_ = checkpoint["scaler_scale"].numpy()
    model.scaler.var_ = checkpoint["scaler_var"].numpy()
    n_samples_seen = checkpoint["n_samples_seen"].numpy()
    model.scaler.n_samples_seen_ = (
        int(n_samples_seen) if n_samples_seen.ndim == 0 else n_samples_seen
    )
    model.scaler.n_features_in_ = N_MODEL_FEATURES
    return model
