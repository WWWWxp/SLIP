"""Fixed parameters used by SLIP."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from slip_audio.core.interpolation import Interpolation


@dataclass(frozen=True)
class SlipSettings:
    top_k: int = 10
    bank_chunk_size: int = 32768
    alpha: float = 0.5
    seed: int = 1234
    feature_model: str = "facebook/hubert-base-ls960"
    feature_revision: str = "cbd73bd518689ab98a9370c74165f4875ccd97d5"
    feature_layer: int = 9
    frechet_eps: float = 1e-6
    interpolation: Interpolation = "trajectory"

    def to_dict(self) -> dict[str, Any]:
        settings = asdict(self)
        if self.interpolation == "trajectory":
            # Existing trajectory-mode run locks omitted this field.
            settings.pop("interpolation")
        return settings


SLIP_SETTINGS = SlipSettings()
