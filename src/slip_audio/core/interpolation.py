from __future__ import annotations

import torch
import torch.nn.functional as F


def slerp(
    source: torch.Tensor,
    neighbor: torch.Tensor,
    *,
    alpha: float = 0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply trajectory-level Slerp to equal ``[B, C, T]`` latent tensors."""

    if source.shape != neighbor.shape or source.ndim != 3:
        raise ValueError(
            f"Slerp expects equal [B, C, T] tensors, got {tuple(source.shape)} and {tuple(neighbor.shape)}."
        )
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be in [0, 1].")

    source_flat = F.normalize(source.flatten(1), p=2, dim=1, eps=eps)
    neighbor_flat = F.normalize(neighbor.flatten(1), p=2, dim=1, eps=eps)
    cosine = (source_flat * neighbor_flat).sum(dim=1).clamp(-1.0, 1.0)
    theta = torch.acos(cosine).view(-1, 1, 1)
    sin_theta = torch.sin(theta)
    source_weight = torch.sin((1.0 - float(alpha)) * theta) / sin_theta.clamp_min(eps)
    neighbor_weight = torch.sin(float(alpha) * theta) / sin_theta.clamp_min(eps)
    spherical = source_weight * source + neighbor_weight * neighbor
    linear = (1.0 - float(alpha)) * source + float(alpha) * neighbor
    # Parallel trajectories make the spherical formula singular; use linear interpolation in that limit.
    result = torch.where(sin_theta.abs() < eps, linear, spherical)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Slerp produced NaN or infinite values.")
    return result
