from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from slip_audio.audio import load_audio, pad_waveforms


class HubertFeatureExtractor:
    """Strict HuBERT extractor; model-load failures never fall back to another feature space."""

    def __init__(
        self,
        *,
        model_name_or_path: str,
        revision: str,
        layer: int,
        device: str,
        local_files_only: bool = False,
    ) -> None:
        from transformers import HubertModel

        self.device = torch.device(device)
        self.layer = int(layer)
        self.sample_rate = 16000
        try:
            self.model = HubertModel.from_pretrained(
                model_name_or_path,
                revision=revision,
                local_files_only=bool(local_files_only),
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load the required HuBERT model {model_name_or_path!r}. "
                "SLIP does not fall back to handcrafted or alternate features."
            ) from exc
        self.model.to(self.device)
        self.model.eval()
        hidden_count = int(getattr(self.model.config, "num_hidden_layers", 0)) + 1
        if not 0 <= self.layer < hidden_count:
            raise ValueError(
                f"HuBERT layer {self.layer} is outside available hidden-state range [0, {hidden_count - 1}]."
            )

    def _hidden_lengths(self, audio_lengths: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "_get_feat_extract_output_lengths"):
            return self.model._get_feat_extract_output_lengths(audio_lengths)
        return torch.div(audio_lengths + 319, 320, rounding_mode="floor").clamp_min(1)

    @torch.no_grad()
    def extract(self, paths: Sequence[str | Path], *, batch_size: int = 8) -> np.ndarray:
        all_features = []
        for start in tqdm(range(0, len(paths), max(1, int(batch_size))), desc="HuBERT features", leave=False):
            batch_paths = paths[start : start + max(1, int(batch_size))]
            waveforms = [load_audio(path, self.sample_rate)[0] for path in batch_paths]
            padded, lengths = pad_waveforms(waveforms)
            audio = padded.squeeze(1).to(self.device, dtype=torch.float32)
            lengths = lengths.to(self.device)
            attention_mask = torch.arange(audio.shape[-1], device=self.device).unsqueeze(0) < lengths.unsqueeze(1)
            outputs = self.model(audio, attention_mask=attention_mask.long(), output_hidden_states=True)
            hidden = outputs.hidden_states[self.layer]
            hidden_lengths = self._hidden_lengths(lengths).clamp_max(hidden.shape[1])
            hidden_mask = torch.arange(hidden.shape[1], device=self.device).unsqueeze(0) < hidden_lengths.unsqueeze(1)
            weights = hidden_mask.to(hidden.dtype).unsqueeze(-1)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
            all_features.append(pooled.cpu().numpy().astype(np.float64))
        if not all_features:
            raise ValueError("No audio paths were supplied for feature extraction.")
        return np.concatenate(all_features, axis=0)
