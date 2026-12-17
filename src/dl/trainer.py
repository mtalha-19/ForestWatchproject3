"""Training loop and evaluation helpers for the PyTorch model."""
import copy
import random
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.dl.data import DLData
from src.dl.model import FireMLP

DEFAULT_PARAMS = {
    "n_layers": 2,
    "hidden_size": 64,
    "dropout": 0.2,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "batch_size": 256,
    "use_pos_weight": False,
}


@dataclass
class TrainResult:
    model: FireMLP
    history: list = field(default_factory=list)  # one dict per epoch
    best_epoch: int = 0
    best_val_f1: float = 0.0
    best_val_auc: float = 0.0
    params: dict = field(default_factory=dict)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(n_features: int, params: dict) -> FireMLP:
    hidden = [int(params["hidden_size"])] * int(params["n_layers"])
    return FireMLP(n_features, hidden, float(params["dropout"]))


def predict_proba(model: nn.Module, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Probability of the positive class for each row (shape: n)."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(X, dtype=torch.float32, device=device))
        return torch.sigmoid(logits).cpu().numpy()


def evaluate(model: nn.Module, X: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict:
    """F1 and ROC-AUC on the positive class, plus a few extra metrics."""
    proba = predict_proba(model, X)
    pred = (proba >= threshold).astype(int)
    y = np.asarray(y).astype(int)
    return {
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def train_model(data: DLData, params: dict | None = None, epochs: int = 60,
                patience: int = 10, seed: int = 42, on_epoch=None,
                device: str = "cpu") -> TrainResult:
    """Train on data.X_train, early-stop on validation F1, return the best epoch's model.

    on_epoch(epoch, metrics) is called after every epoch (used for logging/pruning).
    The test set is never touched here.
    """
    params = {**DEFAULT_PARAMS, **(params or {})}
    set_seed(seed)
    model = build_model(data.n_features, params).to(device)

    pos_weight = None
    if params["use_pos_weight"]:
        n_pos = float(data.y_train.sum())
        pos_weight = torch.tensor([(len(data.y_train) - n_pos) / max(n_pos, 1.0)], device=device)
    train_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    val_loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(params["lr"]),
                                 weight_decay=float(params["weight_decay"]))

    train_ds = TensorDataset(torch.as_tensor(data.X_train), torch.as_tensor(data.y_train))
    loader = DataLoader(train_ds, batch_size=int(params["batch_size"]), shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    X_val = torch.as_tensor(data.X_val, device=device)
    y_val = torch.as_tensor(data.y_val, device=device)

    result = TrainResult(model=model, params=params)
    best_state, bad_epochs, best_f1 = None, 0, -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = train_loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            val_loss = val_loss_fn(model(X_val), y_val).item()
        val = evaluate(model, data.X_val, data.y_val)
        metrics = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss,
                   "val_f1": val["f1"], "val_auc": val["roc_auc"]}
        result.history.append(metrics)
        if on_epoch is not None:
            on_epoch(epoch, metrics)
        if val["f1"] > best_f1:
            best_f1, bad_epochs = val["f1"], 0
            best_state = copy.deepcopy(model.state_dict())
            result.best_epoch, result.best_val_f1, result.best_val_auc = epoch, val["f1"], val["roc_auc"]
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return result