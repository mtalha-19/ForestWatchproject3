"""Packaging of the trained model so the app can call predict_proba(DataFrame)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
MODEL_DIR = Path("models/dl")


class TorchFirePredictor:
    """Preprocessor + PyTorch model. Same predict_proba shape as a scikit-learn model."""

    def __init__(self, preprocessor, model: FireMLP, threshold: float = 0.5):
        self.preprocessor = preprocessor
        self.model = model.eval()
        self.threshold = threshold

    def _features(self, X) -> np.ndarray:
        a = self.preprocessor.transform(X)
        a = a.toarray() if hasattr(a, "toarray") else np.asarray(a)
        return a.astype(np.float32)

    def predict_proba(self, X) -> np.ndarray:
        import torch

        with torch.no_grad():
            p = torch.sigmoid(self.model(torch.as_tensor(self._features(X)))).numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


class NumpyFirePredictor:
    """Same model, but inference in plain numpy (no torch needed in the deployed app)."""

    def __init__(self, preprocessor, layers: list, threshold: float = 0.5):
        self.preprocessor = preprocessor
        self.layers = layers  # list of (weight, bias); ReLU between, none after the last
        self.threshold = threshold

    def predict_proba(self, X) -> np.ndarray:
        a = self.preprocessor.transform(X)
        a = (a.toarray() if hasattr(a, "toarray") else np.asarray(a)).astype(np.float32)
        for i, (w, b) in enumerate(self.layers):
            a = a @ w.T + b
            if i < len(self.layers) - 1:
                a = np.maximum(a, 0.0)
        p = 1.0 / (1.0 + np.exp(-a[:, 0]))
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


def save_predictor(predictor: TorchFirePredictor, folder=MODEL_DIR, extra: dict | None = None) -> Path:
    """Write fire_mlp.pt, config.json, preprocessor.joblib and weights.npz into folder."""
    import torch

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model = predictor.model
    torch.save(model.state_dict(), folder / "fire_mlp.pt")
    config = {**model.config, "threshold": predictor.threshold, **(extra or {})}
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    joblib.dump(predictor.preprocessor, folder / "preprocessor.joblib", compress=3)
    linears = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    arrays = {}
    for i, lin in enumerate(linears):
        arrays[f"w{i}"] = lin.weight.detach().numpy()
        arrays[f"b{i}"] = lin.bias.detach().numpy()
    np.savez(folder / "weights.npz", **arrays)
    return folder


def load_predictor(folder=MODEL_DIR) -> TorchFirePredictor:
    import torch

    from src.dl.model import FireMLP

    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    model = FireMLP(config["n_features"], config["hidden_sizes"], config["dropout"])
    model.load_state_dict(torch.load(folder / "fire_mlp.pt", map_location="cpu", weights_only=True))
    return TorchFirePredictor(joblib.load(folder / "preprocessor.joblib"), model,
                              config.get("threshold", 0.5))


def load_numpy_predictor(folder=MODEL_DIR) -> NumpyFirePredictor:
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    z = np.load(folder / "weights.npz")
    n = len(config["hidden_sizes"]) + 1
    layers = [(z[f"w{i}"], z[f"b{i}"]) for i in range(n)]
    return NumpyFirePredictor(joblib.load(folder / "preprocessor.joblib"), layers,
                              config.get("threshold", 0.5))