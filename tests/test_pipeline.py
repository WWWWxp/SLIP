from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from slip_audio import cli
from slip_audio.audio import load_audio, save_audio
from slip_audio.data.manifest import AudioItem, write_manifest
from slip_audio.pipeline import SlipEvaluator
from slip_audio.types import AudioBatch, LatentBatch, VAEInfo


class ToyAdapter:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self._info = VAEInfo(
            name="toy",
            sample_rate=16000,
            output_sample_rate=16000,
            frame_rate=4000.0,
            version="test",
        )

    @property
    def info(self) -> VAEInfo:
        return self._info

    def to(self, device):
        self.device = torch.device(device)
        return self

    def eval(self):
        return self

    def encode(self, audio: AudioBatch) -> LatentBatch:
        values = F.avg_pool1d(audio.values, kernel_size=4, stride=4, ceil_mode=True)
        values = torch.cat([values, values.square()], dim=1)
        lengths = torch.div(audio.lengths + 3, 4, rounding_mode="floor")
        return LatentBatch(values=values, lengths=lengths)

    def decode(self, latents: LatentBatch) -> AudioBatch:
        values = F.interpolate(latents.values[:, :1], scale_factor=4, mode="linear", align_corners=False)
        return AudioBatch(values=values, lengths=latents.lengths * 4, sample_rate=16000)


class ToyFeatureExtractor:
    def extract(self, paths: list[Path], *, batch_size: int = 8) -> np.ndarray:
        rows = []
        for path in paths:
            waveform, _ = load_audio(path, 16000)
            rows.append(
                [
                    float(waveform.mean()),
                    float(waveform.std(unbiased=False)),
                    float(waveform.abs().max()),
                ]
            )
        return np.asarray(rows, dtype=np.float64)


def make_test_manifest(tmp_path: Path) -> Path:
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    items = []
    base = torch.linspace(0.0, 1.0, 160)
    for index in range(4):
        waveform = (0.1 + index * 0.02) * torch.sin(base * (index + 1) * 12.0).unsqueeze(0)
        path = audio_dir / f"item{index}.wav"
        save_audio(path, waveform, 16000)
        items.append(AudioItem(id=f"item{index}", audio_path=path, split="test"))
    return write_manifest(items, tmp_path / "manifest.jsonl")


def test_pipeline_runs_and_resumes_without_loading_hubert(tmp_path: Path) -> None:
    manifest = make_test_manifest(tmp_path)
    output = tmp_path / "run"
    evaluator = SlipEvaluator(
        adapter=ToyAdapter(),
        manifest=manifest,
        output_dir=output,
        device="cpu",
        encode_batch_size=2,
        neighbor_chunk_size=8,
        feature_extractor=ToyFeatureExtractor(),
    )
    first = evaluator.run()
    second = evaluator.run()
    assert np.isfinite(first.score)
    assert first.score == second.score
    assert first.num_items == 4
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert "interpolation" not in metrics["configuration"]
    assert len(list((output / "decoded" / "test").glob("*.wav"))) == 4


def test_cli_framewise_protocol_is_resumable_and_keeps_its_own_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = make_test_manifest(tmp_path)
    output = tmp_path / "run"
    config = {"runtime": {"device": "cpu", "encode_batch_size": 2, "neighbor_chunk_size": 8}}
    monkeypatch.setattr(cli, "_run_inputs", lambda _: (config, ToyAdapter(), manifest, str(output)))
    monkeypatch.setattr(
        cli, "SlipEvaluator", lambda **kwargs: SlipEvaluator(**kwargs, feature_extractor=ToyFeatureExtractor())
    )
    args = ["evaluate", "toy.yaml"]
    cli.main(args)

    metrics_path = output / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["configuration"]["interpolation"] == "framewise"
    assert metrics["configuration"]["seed"] == 1234
    assert np.isfinite(metrics["slip"])
    cli.main(args)
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == metrics
    with pytest.raises(RuntimeError, match="Use a new output directory"):
        cli.main([*args, "--interpolation", "trajectory", "--seed", "1234"])
