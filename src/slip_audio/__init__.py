"""Public API for SLIP audio-VAE evaluation."""

from slip_audio.pipeline import EvaluationResult, SlipEvaluator, evaluate
from slip_audio.settings import SLIP_SETTINGS, SlipSettings
from slip_audio.types import AudioBatch, LatentBatch, VAEInfo

__all__ = [
    "AudioBatch",
    "EvaluationResult",
    "LatentBatch",
    "SLIP_SETTINGS",
    "SlipSettings",
    "SlipEvaluator",
    "VAEInfo",
    "evaluate",
]

__version__ = "0.1.0.dev0"
