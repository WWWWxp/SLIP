"""Template for connecting a continuous speech VAE to SLIP."""

from __future__ import annotations

import torch

from slip_audio.types import AudioBatch, LatentBatch, VAEInfo


class MyVAEAdapter:
    def __init__(
        self,
        checkpoint_path: str,
        sample_rate: int = 24000,
        output_sample_rate: int | None = None,
    ) -> None:
        self.model = self._load_model(checkpoint_path)
        self._info = VAEInfo(
            name="my-vae",
            sample_rate=int(sample_rate),
            output_sample_rate=int(output_sample_rate or sample_rate),
            encode_mode="mean",
            version="checkpoint-name",
        )

    @staticmethod
    def _load_model(checkpoint_path: str):
        raise NotImplementedError("Load your VAE checkpoint in MyVAEAdapter._load_model().")

    @property
    def info(self) -> VAEInfo:
        return self._info

    def to(self, device: str | torch.device) -> MyVAEAdapter:
        self.model.to(device)
        return self

    def eval(self) -> MyVAEAdapter:
        self.model.eval()
        return self

    def encode(self, audio: AudioBatch) -> LatentBatch:
        audio.validate()
        raise NotImplementedError("Call your encoder and return LatentBatch in MyVAEAdapter.encode().")

    def decode(self, latents: LatentBatch) -> AudioBatch:
        latents.validate()
        raise NotImplementedError("Call your decoder and return AudioBatch in MyVAEAdapter.decode().")
