from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol, runtime_checkable

import torch


@dataclass(frozen=True)
class VAEInfo:
    """Stable metadata needed to compare VAE evaluation runs."""

    name: str
    sample_rate: int
    output_sample_rate: int
    latent_layout: str = "BCT"
    encode_mode: str = "deterministic"
    frame_rate: float | None = None
    version: str = "unknown"

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("VAEInfo.name must not be empty.")
        if self.sample_rate <= 0 or self.output_sample_rate <= 0:
            raise ValueError("VAE sample rates must be positive.")
        if self.latent_layout != "BCT":
            raise ValueError("SLIP currently requires latent_layout='BCT'.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AudioBatch:
    """Padded mono waveforms and their unpadded lengths."""

    values: torch.Tensor
    lengths: torch.Tensor
    sample_rate: int

    def validate(self) -> None:
        if self.values.ndim != 3 or self.values.shape[1] != 1:
            raise ValueError(f"AudioBatch.values must have shape [B, 1, T], got {tuple(self.values.shape)}.")
        if self.lengths.ndim != 1 or self.lengths.shape[0] != self.values.shape[0]:
            raise ValueError("AudioBatch.lengths must have shape [B].")
        if bool((self.lengths <= 0).any()) or bool((self.lengths > self.values.shape[-1]).any()):
            raise ValueError("AudioBatch contains invalid lengths.")
        if self.sample_rate <= 0:
            raise ValueError("AudioBatch.sample_rate must be positive.")
        if not bool(torch.isfinite(self.values).all()):
            raise ValueError("AudioBatch contains NaN or infinite values.")

    def to(self, device: str | torch.device) -> AudioBatch:
        return AudioBatch(
            values=self.values.to(device),
            lengths=self.lengths.to(device),
            sample_rate=self.sample_rate,
        )


@dataclass
class LatentBatch:
    """Padded continuous latent trajectories in [B, C, T] layout."""

    values: torch.Tensor
    lengths: torch.Tensor

    def validate(self) -> None:
        if self.values.ndim != 3:
            raise ValueError(f"LatentBatch.values must have shape [B, C, T], got {tuple(self.values.shape)}.")
        if self.lengths.ndim != 1 or self.lengths.shape[0] != self.values.shape[0]:
            raise ValueError("LatentBatch.lengths must have shape [B].")
        if bool((self.lengths <= 0).any()) or bool((self.lengths > self.values.shape[-1]).any()):
            raise ValueError("LatentBatch contains invalid lengths.")
        if not bool(torch.isfinite(self.values).all()):
            raise ValueError("LatentBatch contains NaN or infinite values.")

    def to(self, device: str | torch.device) -> LatentBatch:
        return LatentBatch(values=self.values.to(device), lengths=self.lengths.to(device))


@runtime_checkable
class VAEAdapter(Protocol):
    """Interface implemented by built-in and third-party VAE adapters."""

    @property
    def info(self) -> VAEInfo:
        ...

    def encode(self, audio: AudioBatch) -> LatentBatch:
        ...

    def decode(self, latents: LatentBatch) -> AudioBatch:
        ...

    def to(self, device: str | torch.device) -> VAEAdapter:
        ...

    def eval(self) -> VAEAdapter:
        ...
