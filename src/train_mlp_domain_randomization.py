"""Train the domain-randomized MLP on both devices and save its inference artifact."""
import numpy as np

from .data import load_all
from .pipelines.mlp_domain_randomization import MODEL_PATH, build, save_model


def main():
    data = load_all()
    X = np.concatenate((data["A"][0], data["B"][0]))
    y = np.concatenate((data["A"][1], data["B"][1]))
    model = build().fit(X, y)
    save_model(model)
    print(f"Trained on {len(y)} samples and saved model to {MODEL_PATH}.")


if __name__ == "__main__":
    main()
