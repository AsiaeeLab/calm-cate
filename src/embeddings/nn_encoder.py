"""Neural-style encoders for MOSAIC-NN and HTCE baselines."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None


class RandomMLPEncoder:
    """
    Fast nonlinear encoder using fixed random MLP features + PCA compression.

    This keeps runtime tractable across thousands of simulation fits while still
    introducing nonlinear feature maps.
    """

    def __init__(
        self,
        input_dim: int,
        embed_dim: int = 5,
        hidden_dims: tuple[int, int] = (64, 32),
        random_state: int = 0,
    ):
        self.input_dim = int(input_dim)
        self.embed_dim = int(embed_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.random_state = int(random_state)

        self._scaler = StandardScaler()
        self._pca: PCA | None = None
        self._weights: list[np.ndarray] = []
        self._biases: list[np.ndarray] = []

    def _init_params(self):
        rng = np.random.default_rng(self.random_state)
        dims = [self.input_dim, *self.hidden_dims]
        self._weights = []
        self._biases = []
        for din, dout in zip(dims[:-1], dims[1:]):
            W = rng.standard_normal((din, dout)) / np.sqrt(max(din, 1))
            b = rng.standard_normal((dout,)) * 0.05
            self._weights.append(W)
            self._biases.append(b)

    @staticmethod
    def _relu(x):
        return np.maximum(x, 0.0)

    def _hidden(self, X_scaled: np.ndarray) -> np.ndarray:
        H = X_scaled
        for W, b in zip(self._weights, self._biases):
            H = self._relu(H @ W + b)
        return H

    def fit(self, X: np.ndarray):
        self._init_params()
        Xs = self._scaler.fit_transform(X)
        H = self._hidden(Xs)
        n_comp = min(self.embed_dim, H.shape[1], H.shape[0])
        self._pca = PCA(n_components=n_comp, random_state=self.random_state)
        self._pca.fit(H)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self._pca is None:
            raise RuntimeError("Call fit before transform")
        Xs = self._scaler.transform(X)
        H = self._hidden(Xs)
        return self._pca.transform(H)


if nn is not None:

    class Encoder(nn.Module):
        """MLP encoder mapping input features to d-dimensional embedding."""

        def __init__(self, input_dim: int, embed_dim: int, hidden_dims: list[int] | None = None):
            super().__init__()
            hidden_dims = hidden_dims or [64, 32]
            layers = []
            prev_dim = input_dim
            for h in hidden_dims:
                layers += [nn.Linear(prev_dim, h), nn.ReLU(), nn.BatchNorm1d(h)]
                prev_dim = h
            layers.append(nn.Linear(prev_dim, embed_dim))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)


    class OutcomeHead(nn.Module):
        """Per-arm outcome prediction from embedding."""

        def __init__(self, embed_dim: int):
            super().__init__()
            self.linear = nn.Linear(embed_dim, 1)

        def forward(self, h):
            return self.linear(h).squeeze(-1)


    class MOSAICNet(nn.Module):
        """Full MOSAIC neural network container."""

        def __init__(self, p_zv: int, p_uz: int, embed_dim: int, hidden_dims: list[int] | None = None):
            super().__init__()
            hidden_dims = hidden_dims or [64, 32]
            self.phi_o = Encoder(p_zv, embed_dim, hidden_dims)
            self.phi_r = Encoder(p_uz, embed_dim, hidden_dims)
            self.mu_1 = OutcomeHead(embed_dim)
            self.mu_0 = OutcomeHead(embed_dim)

        def forward_os(self, zv, a):
            h = self.phi_o(zv)
            return torch.where(a == 1, self.mu_1(h), self.mu_0(h))

        def forward_rct(self, uz):
            h = self.phi_r(uz)
            return self.mu_1(h), self.mu_0(h)

else:

    class Encoder:  # pragma: no cover
        pass

    class OutcomeHead:  # pragma: no cover
        pass

    class MOSAICNet:  # pragma: no cover
        pass
