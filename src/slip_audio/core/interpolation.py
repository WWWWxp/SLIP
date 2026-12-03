from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F

Interpolation = Literal["trajectory", "framewise"]


def slerp(
    source: torch.Tensor,
    neighbor: torch.Tensor,
    *,
    alpha: float = 0.5,
    eps: float = 1e-6,
    mode: Interpolation = "trajectory",
) -> torch.Tensor:
    """Apply Slerp to equal ``[B, C, T]`` latent tensors."""

    if source.shape != neighbor.shape or source.ndim != 3:
        raise ValueError(
            f"Slerp expects equal [B, C, T] tensors, got {tuple(source.shape)} and {tuple(neighbor.shape)}."
        )
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be in [0, 1].")

    if mode == "trajectory":
        normalized_source = F.normalize(source.flatten(1), p=2, dim=1, eps=eps)
        normalized_neighbor = F.normalize(neighbor.flatten(1), p=2, dim=1, eps=eps)
        cosine = (normalized_source * normalized_neighbor).sum(dim=1).view(-1, 1, 1)
        zero_norm = None
    elif mode == "framewise":
        normalized_source = F.normalize(source, p=2, dim=1, eps=eps)
        normalized_neighbor = F.normalize(neighbor, p=2, dim=1, eps=eps)
        cosine = (normalized_source * normalized_neighbor).sum(dim=1, keepdim=True)
        zero_norm = (source.norm(dim=1, keepdim=True) <= eps) | (neighbor.norm(dim=1, keepdim=True) <= eps)
    else:
        raise ValueError(f"Unknown Slerp mode: {mode!r}.")
    theta = torch.acos(cosine.clamp(-1.0, 1.0))
    sin_theta = torch.sin(theta)
    source_weight = torch.sin((1.0 - float(alpha)) * theta) / sin_theta.clamp_min(eps)
    neighbor_weight = torch.sin(float(alpha) * theta) / sin_theta.clamp_min(eps)
    spherical = source_weight * source + neighbor_weight * neighbor
    linear = (1.0 - float(alpha)) * source + float(alpha) * neighbor
    # Singular angles and zero-norm frame pairs use the linear interpolation limit.
    fallback = sin_theta.abs() < eps
    if zero_norm is not None:
        fallback = fallback | zero_norm
    result = torch.where(fallback, linear, spherical)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Slerp produced NaN or infinite values.")
    return result
