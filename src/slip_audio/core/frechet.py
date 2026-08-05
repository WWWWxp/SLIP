from __future__ import annotations

import numpy as np
from scipy.linalg import sqrtm


def covariance(features: np.ndarray) -> np.ndarray:
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError(f"Expected non-empty [N, D] features, got {features.shape}.")
    if features.shape[0] == 1:
        return np.eye(features.shape[1], dtype=np.float64) * 1e-6
    return np.cov(features.astype(np.float64), rowvar=False)


def frechet_distance(real_features: np.ndarray, synth_features: np.ndarray, *, eps: float = 1e-6) -> float:
    """Compute Gaussian Fréchet distance with diagonal covariance regularization."""

    real = np.asarray(real_features, dtype=np.float64)
    synth = np.asarray(synth_features, dtype=np.float64)
    if real.ndim != 2 or synth.ndim != 2 or real.shape[1:] != synth.shape[1:]:
        raise ValueError(f"Feature shapes must be [N, D] with the same D, got {real.shape} and {synth.shape}.")
    if real.shape[0] == 0 or synth.shape[0] == 0:
        raise ValueError("Feature sets must not be empty.")

    real_mu = real.mean(axis=0)
    synth_mu = synth.mean(axis=0)
    real_cov = covariance(real)
    synth_cov = covariance(synth)
    eye = np.eye(real.shape[1], dtype=np.float64)
    real_cov = real_cov + eye * float(eps)
    synth_cov = synth_cov + eye * float(eps)
    covariance_mean = sqrtm(real_cov @ synth_cov)
    if np.iscomplexobj(covariance_mean):
        imaginary = float(np.max(np.abs(covariance_mean.imag)))
        if imaginary > 1e-3:
            raise ValueError(f"Fréchet covariance square root has a large imaginary component: {imaginary}.")
        covariance_mean = covariance_mean.real
    delta = real_mu - synth_mu
    score = delta @ delta + np.trace(real_cov + synth_cov - 2.0 * covariance_mean)
    return float(max(float(score), 0.0))
