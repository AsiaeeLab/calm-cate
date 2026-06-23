"""Linear projection encoders for MOSAIC-Lin."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class LinearProjectionEncoder:
    """PCA-based shared encoder with a Z->V ridge imputer for RCT mapping."""

    def __init__(self, n_components: int = 5, ridge_alpha: float = 1.0, random_state: int = 0):
        self.n_components = int(n_components)
        self.ridge_alpha = float(ridge_alpha)
        self.random_state = int(random_state)
        self._pca_pipe: Pipeline | None = None
        self._imputer: Ridge | None = None

    def fit(self, Z_os: np.ndarray, V_os: np.ndarray):
        X_zv = np.hstack([Z_os, V_os])
        n_comp = min(self.n_components, X_zv.shape[1], X_zv.shape[0])
        self._pca_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_comp, random_state=self.random_state)),
            ]
        )
        self._pca_pipe.fit(X_zv)

        self._imputer = Ridge(alpha=self.ridge_alpha)
        self._imputer.fit(Z_os, V_os)
        return self

    def transform_os(self, Z_os: np.ndarray, V_os: np.ndarray) -> np.ndarray:
        if self._pca_pipe is None:
            raise RuntimeError("Call fit before transform_os")
        return self._pca_pipe.transform(np.hstack([Z_os, V_os]))

    def transform_rct(self, Z_rct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._pca_pipe is None or self._imputer is None:
            raise RuntimeError("Call fit before transform_rct")
        V_hat = self._imputer.predict(Z_rct)
        X_zv_hat = np.hstack([Z_rct, V_hat])
        H_rct = self._pca_pipe.transform(X_zv_hat)
        return H_rct, V_hat
