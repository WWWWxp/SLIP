"""SLIP adapter for the public Semantic-VAE implementation.

Upstream project: https://github.com/ZhikangNiu/Semantic-VAE
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from slip_audio.types import AudioBatch, LatentBatch, VAEInfo


def _ceil_div_lengths(lengths: torch.Tensor, divisor: int) -> torch.Tensor:
    return torch.div(lengths + divisor - 1, divisor, rounding_mode="floor")


class SemanticVAEAdapter:
    """Deterministic posterior-mean adapter for Semantic-VAE."""

    def __init__(self, checkpoint_dir: str, version: str = "semantic-vae") -> None:
        try:
            import dac
            from dac.model.dac import DAC
        except ImportError as exc:
            raise ImportError(
                "Install Semantic-VAE first: git clone https://github.com/ZhikangNiu/Semantic-VAE.git && "
                "python -m pip install -e Semantic-VAE"
            ) from exc

        checkpoint = Path(checkpoint_dir).expanduser().resolve()
        metadata_path = checkpoint / "metainfo.json"
        weights_path = checkpoint / "dac" / "ema_state_dict.pth"
        if not metadata_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(
                f"Expected metainfo.json and dac/ema_state_dict.pth under {checkpoint}."
            )

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        model_args = dict(metadata["DAC"])
        semantic_vae_root = Path(dac.__file__).resolve().parent.parent
        bigvgan_config = Path(model_args["bigvgan_conf"])
        if not bigvgan_config.is_absolute():
            bigvgan_config = semantic_vae_root / bigvgan_config
        model_args["bigvgan_conf"] = str(bigvgan_config.resolve())

        self.model = DAC(**model_args)
        if not hasattr(self.model, "projectors"):
            raise RuntimeError("The installed Semantic-VAE model does not expose the expected projectors module.")
        del self.model.projectors

        checkpoint_state = torch.load(weights_path, map_location="cpu", weights_only=True)
        checkpoint_state = {
            key.removeprefix("ema_model."): value
            for key, value in checkpoint_state.items()
            if not key.removeprefix("ema_model.").startswith("projectors")
        }
        model_keys = set(self.model.state_dict())
        state_dict = {key: value for key, value in checkpoint_state.items() if key in model_keys}
        missing_keys = sorted(model_keys - set(state_dict))
        if missing_keys:
            raise RuntimeError(
                f"Semantic-VAE checkpoint is missing parameters required by the installed code: {missing_keys}"
            )
        self.model.load_state_dict(state_dict, strict=True)

        self.model.eval()
        self.hop_length = int(self.model.hop_length)
        self._info = VAEInfo(
            name="semantic-vae",
            sample_rate=int(self.model.sample_rate),
            output_sample_rate=int(self.model.sample_rate),
            encode_mode="mean",
            frame_rate=float(self.model.sample_rate) / self.hop_length,
            version=version,
        )

    @property
    def info(self) -> VAEInfo:
        return self._info

    def to(self, device: str | torch.device) -> SemanticVAEAdapter:
        self.model.to(device)
        return self

    def eval(self) -> SemanticVAEAdapter:
        self.model.eval()
        return self

    @torch.inference_mode()
    def encode(self, audio: AudioBatch) -> LatentBatch:
        audio.validate()
        padded = self.model.preprocess(audio.values, audio.sample_rate)
        _, mean, _, _ = self.model.encode(padded)
        values = mean.transpose(1, 2).contiguous()
        lengths = _ceil_div_lengths(audio.lengths, self.hop_length)
        return LatentBatch(values=values, lengths=lengths)

    @torch.inference_mode()
    def decode(self, latents: LatentBatch) -> AudioBatch:
        latents.validate()
        values = self.model.decode(latents.values.transpose(1, 2).contiguous())
        lengths = (latents.lengths * self.hop_length).clamp_max(values.shape[-1])
        return AudioBatch(values=values, lengths=lengths, sample_rate=self.info.output_sample_rate)
