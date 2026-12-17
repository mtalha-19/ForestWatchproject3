"""PyTorch model for fire-intensity classification."""
from torch import nn


class FireMLP(nn.Module):
    """Small multi-layer perceptron. Outputs one logit per row (no sigmoid)."""

    def __init__(self, n_features: int, hidden_sizes=(64, 32), dropout: float = 0.2):
        super().__init__()
        self.config = {
            "n_features": int(n_features),
            "hidden_sizes": [int(h) for h in hidden_sizes],
            "dropout": float(dropout),
        }
        layers, prev = [], int(n_features)
        for h in self.config["hidden_sizes"]:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.config["dropout"])]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)