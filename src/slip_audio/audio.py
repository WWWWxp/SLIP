from __future__ import annotations

from pathlib import Path

import soundfile as sf
import torch
import torchaudio


def load_audio(path: str | Path, sample_rate: int) -> tuple[torch.Tensor, int]:
    samples, source_rate = sf.read(str(Path(path).expanduser()), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(samples.T.copy())
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if int(source_rate) != int(sample_rate):
        waveform = torchaudio.functional.resample(waveform, int(source_rate), int(sample_rate))
    if not bool(torch.isfinite(waveform).all()):
        raise ValueError(f"Audio contains NaN or infinite values: {path}")
    return waveform.contiguous(), int(sample_rate)


def save_audio(path: str | Path, waveform: torch.Tensor, sample_rate: int) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    values = waveform.detach().cpu().to(torch.float32)
    if values.ndim == 1:
        values = values.unsqueeze(0)
    if values.ndim != 2:
        raise ValueError(f"Waveform must have shape [C, T], got {tuple(values.shape)}.")
    sf.write(str(target), values.clamp(-1.0, 1.0).transpose(0, 1).numpy(), int(sample_rate))


def pad_waveforms(waveforms: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    if not waveforms:
        raise ValueError("Cannot pad an empty waveform list.")
    lengths = torch.tensor([value.shape[-1] for value in waveforms], dtype=torch.long)
    max_length = int(lengths.max().item())
    padded = [torch.nn.functional.pad(value, (0, max_length - value.shape[-1])) for value in waveforms]
    return torch.stack(padded, dim=0), lengths
