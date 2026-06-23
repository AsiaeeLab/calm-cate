"""Alignment losses and utilities for embedding matching."""

from __future__ import annotations

import numpy as np


def median_heuristic_bandwidth(X: np.ndarray, Y: np.ndarray) -> float:
    XY = np.vstack([X, Y])
    if XY.shape[0] < 2:
        return 1.0
    idx = np.random.default_rng(0).choice(XY.shape[0], size=min(400, XY.shape[0]), replace=False)
    S = XY[idx]
    d2 = np.sum((S[:, None, :] - S[None, :, :]) ** 2, axis=-1)
    med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
    return float(np.sqrt(max(med, 1e-6)))


def _rbf_kernel(X: np.ndarray, Y: np.ndarray, sigma: float) -> np.ndarray:
    d2 = np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=-1)
    return np.exp(-d2 / (2.0 * sigma**2 + 1e-12))


def mmd_rbf(X: np.ndarray, Y: np.ndarray, sigma: float | None = None) -> float:
    if sigma is None:
        sigma = median_heuristic_bandwidth(X, Y)
    Kxx = _rbf_kernel(X, X, sigma)
    Kyy = _rbf_kernel(Y, Y, sigma)
    Kxy = _rbf_kernel(X, Y, sigma)
    return float(np.mean(Kxx) + np.mean(Kyy) - 2.0 * np.mean(Kxy))


def moment_match_transform(source: np.ndarray, target: np.ndarray):
    """
    Compute affine transform for target embeddings to match source moments.

    Returns callables parameters (scale, shift) where:
      aligned_target = target * scale + shift
    """
    src_mu = np.mean(source, axis=0)
    src_sd = np.std(source, axis=0) + 1e-6
    tgt_mu = np.mean(target, axis=0)
    tgt_sd = np.std(target, axis=0) + 1e-6

    scale = src_sd / tgt_sd
    shift = src_mu - tgt_mu * scale
    return scale, shift


def apply_moment_match(target: np.ndarray, scale: np.ndarray, shift: np.ndarray) -> np.ndarray:
    return target * scale + shift


def contrastive_alignment_loss(source: np.ndarray, target: np.ndarray) -> float:
    """Simple distance-based proxy loss."""
    n = min(source.shape[0], target.shape[0])
    if n == 0:
        return 0.0
    return float(np.mean((source[:n] - target[:n]) ** 2))


def adversarial_domain_proxy(source: np.ndarray, target: np.ndarray) -> float:
    """Proxy for domain distinguishability using mean-shift magnitude."""
    return float(np.linalg.norm(np.mean(source, axis=0) - np.mean(target, axis=0)))
