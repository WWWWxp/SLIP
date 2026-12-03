from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from slip_audio.audio import load_audio, pad_waveforms, save_audio
from slip_audio.core.frechet import frechet_distance
from slip_audio.core.interpolation import slerp
from slip_audio.core.neighbors import sample_topk_frame_neighbors
from slip_audio.data.manifest import AudioItem, artifact_name, load_manifest, manifest_fingerprint
from slip_audio.features import HubertFeatureExtractor
from slip_audio.settings import SLIP_SETTINGS, SlipSettings
from slip_audio.types import AudioBatch, LatentBatch, VAEAdapter


@dataclass(frozen=True)
class EvaluationResult:
    score: float
    num_items: int
    output_dir: Path
    metrics_path: Path


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def _feature_source_fingerprint(model_name_or_path: str, revision: str) -> str:
    path = Path(model_name_or_path).expanduser()
    if not path.exists():
        return f"hf:{model_name_or_path}@{revision}"
    path = path.resolve()
    candidates = [path] if path.is_file() else sorted(value for value in path.rglob("*") if value.is_file())
    digest = hashlib.sha256()
    for candidate in candidates:
        digest.update(candidate.relative_to(path.parent if path.is_file() else path).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return f"local-sha256:{digest.hexdigest()}"


class SlipEvaluator:
    def __init__(
        self,
        *,
        adapter: VAEAdapter,
        manifest: str | Path | list[AudioItem],
        output_dir: str | Path,
        device: str = "cuda",
        encode_batch_size: int = 8,
        feature_batch_size: int = 8,
        neighbor_chunk_size: int = 256,
        local_files_only: bool = False,
        offload_vae_during_search: bool = True,
        feature_extractor: Any | None = None,
        settings: SlipSettings = SLIP_SETTINGS,
    ) -> None:
        self.adapter = adapter
        self.items = load_manifest(manifest) if not isinstance(manifest, list) else list(manifest)
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.settings = settings
        self.device = str(device)
        self.encode_batch_size = int(encode_batch_size)
        self.feature_batch_size = int(feature_batch_size)
        self.neighbor_chunk_size = int(neighbor_chunk_size)
        if min(self.encode_batch_size, self.feature_batch_size, self.neighbor_chunk_size) <= 0:
            raise ValueError("Batch and chunk sizes must be positive.")
        self.local_files_only = bool(local_files_only)
        self.offload_vae_during_search = bool(offload_vae_during_search)
        self.feature_extractor = feature_extractor
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def encoded_dir(self) -> Path:
        return self.output_dir / "encoded"

    @property
    def perturbed_dir(self) -> Path:
        return self.output_dir / "perturbed"

    @property
    def decoded_dir(self) -> Path:
        return self.output_dir / "decoded"

    def _lock_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "slip_settings": self.settings.to_dict(),
            "dataset_fingerprint": manifest_fingerprint(self.items),
            "num_items": len(self.items),
            "vae": self.adapter.info.to_dict(),
            "feature_source_fingerprint": _feature_source_fingerprint(
                self.settings.feature_model,
                self.settings.feature_revision,
            ),
            "runtime": {
                "device": self.device,
                "encode_batch_size": self.encode_batch_size,
                "feature_batch_size": self.feature_batch_size,
                "neighbor_chunk_size": self.neighbor_chunk_size,
                "audio_fingerprint": "sha256-content",
            },
        }

    def _prepare_lock(self) -> dict[str, Any]:
        lock_path = self.output_dir / "run.lock.json"
        print("[prepare] Fingerprinting the dataset and validating the run lock.", flush=True)
        expected = self._lock_payload()
        if lock_path.exists():
            actual = _read_json(lock_path)
            if actual != expected:
                raise RuntimeError(
                    f"Output directory belongs to a different dataset, adapter, or SLIP setting: {self.output_dir}. "
                    "Use a new output directory instead of mixing caches."
                )
        else:
            _write_json(lock_path, expected)
        return expected

    def _encoded_path(self, item: AudioItem) -> Path:
        return self.encoded_dir / item.split / f"{artifact_name(item.id)}.pt"

    def _perturbed_path(self, item: AudioItem) -> Path:
        return self.perturbed_dir / item.split / f"{artifact_name(item.id)}.pt"

    def _decoded_path(self, item: AudioItem) -> Path:
        return self.decoded_dir / item.split / f"{artifact_name(item.id)}.wav"

    def _encode(self) -> None:
        success = self.encoded_dir / "_SUCCESS"
        if success.exists() and all(self._encoded_path(item).exists() for item in self.items):
            print(f"[encode] Reusing {len(self.items)} cached latents.", flush=True)
            return
        self.adapter.to(self.device).eval()
        model_rate = int(self.adapter.info.sample_rate)
        for start in tqdm(range(0, len(self.items), self.encode_batch_size), desc="Encoding VAE latents"):
            batch_items = self.items[start : start + self.encode_batch_size]
            missing = [item for item in batch_items if not self._encoded_path(item).exists()]
            if not missing:
                continue
            waveforms = [load_audio(item.audio_path, model_rate)[0] for item in missing]
            values, lengths = pad_waveforms(waveforms)
            audio = AudioBatch(values=values, lengths=lengths, sample_rate=model_rate).to(self.device)
            audio.validate()
            with torch.no_grad():
                latents = self.adapter.encode(audio)
            latents.validate()
            if latents.values.shape[0] != len(missing):
                raise ValueError("Adapter.encode returned a different batch size.")
            for index, item in enumerate(missing):
                length = int(latents.lengths[index].item())
                value = latents.values[index : index + 1, :, :length].detach().cpu().contiguous()
                target = self._encoded_path(item)
                target.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"values": value, "length": length, "id": item.id, "split": item.split}, target)
        success.write_text("ok\n", encoding="utf-8")
        if self.offload_vae_during_search and self.device.startswith("cuda"):
            self.adapter.to("cpu")
            torch.cuda.empty_cache()

    @staticmethod
    def _load_latent(path: Path) -> torch.Tensor:
        payload = torch.load(path, map_location="cpu")
        value = payload["values"].to(torch.float32)
        length = int(payload["length"])
        return value[:, :, :length].contiguous()

    def _offload_adapter(self) -> None:
        if self.offload_vae_during_search and self.device.startswith("cuda"):
            self.adapter.to("cpu")
            torch.cuda.empty_cache()

    def _perturb(self) -> None:
        success = self.perturbed_dir / "_SUCCESS"
        if success.exists() and all(self._perturbed_path(item).exists() for item in self.items):
            print(f"[perturb] Reusing {len(self.items)} cached perturbed latents.", flush=True)
            return

        for split in sorted({item.split for item in self.items}):
            split_items = [item for item in self.items if item.split == split]
            missing = [item for item in split_items if not self._perturbed_path(item).exists()]
            if not missing:
                continue

            self._offload_adapter()
            latents = [self._load_latent(self._encoded_path(item)) for item in split_items]
            print(
                f"[perturb] Exact top-{self.settings.top_k} frame search for "
                f"split={split!r}, items={len(split_items)}.",
                flush=True,
            )
            neighbors = sample_topk_frame_neighbors(
                latents,
                item_ids=[item.id for item in split_items],
                split=split,
                top_k=self.settings.top_k,
                seed=self.settings.seed,
                chunk_size=self.neighbor_chunk_size,
                bank_chunk_size=self.settings.bank_chunk_size,
                device=self.device,
            )
            for item, source, neighbor in tqdm(
                zip(split_items, latents, neighbors),
                total=len(split_items),
                desc=f"Slerp {split}",
            ):
                target = self._perturbed_path(item)
                if target.exists():
                    continue
                perturbed = slerp(
                    source.to(self.device),
                    neighbor.to(self.device),
                    alpha=self.settings.alpha,
                    mode=self.settings.interpolation,
                ).cpu()
                target.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"values": perturbed, "length": perturbed.shape[-1], "id": item.id, "split": item.split},
                    target,
                )
        success.parent.mkdir(parents=True, exist_ok=True)
        success.write_text("ok\n", encoding="utf-8")

    def _decode(self) -> None:
        success = self.decoded_dir / "_SUCCESS"
        if success.exists() and all(self._decoded_path(item).exists() for item in self.items):
            print(f"[decode] Reusing {len(self.items)} decoded perturbations.", flush=True)
            return

        self.adapter.to(self.device).eval()
        for item in tqdm(self.items, desc="Decoding perturbations"):
            output_path = self._decoded_path(item)
            if output_path.exists():
                continue
            perturbed = self._load_latent(self._perturbed_path(item)).to(self.device)
            batch = LatentBatch(
                values=perturbed,
                lengths=torch.tensor([perturbed.shape[-1]], device=self.device, dtype=torch.long),
            )
            with torch.inference_mode():
                decoded = self.adapter.decode(batch)
            decoded.validate()
            audio_length = int(decoded.lengths[0].item())
            save_audio(output_path, decoded.values[0, :, :audio_length], int(decoded.sample_rate))

        success.parent.mkdir(parents=True, exist_ok=True)
        success.write_text("ok\n", encoding="utf-8")
        self._offload_adapter()

    def _features(self, kind: str, paths: list[Path]) -> np.ndarray:
        cache_path = self.output_dir / "features" / f"{kind}.npz"
        if cache_path.exists():
            payload = np.load(cache_path, allow_pickle=False)
            features = payload["features"].astype(np.float64)
            if features.shape[0] != len(paths):
                raise RuntimeError(f"Feature cache count mismatch: {cache_path}")
            print(f"[features] Reusing {features.shape[0]} cached {kind} embeddings.", flush=True)
            return features
        extractor = self.feature_extractor
        if extractor is None:
            extractor = HubertFeatureExtractor(
                model_name_or_path=self.settings.feature_model,
                revision=self.settings.feature_revision,
                layer=self.settings.feature_layer,
                device=self.device,
                local_files_only=self.local_files_only,
            )
            self.feature_extractor = extractor
        print(f"[features] Extracting {len(paths)} {kind} HuBERT embeddings.", flush=True)
        features = extractor.extract(paths, batch_size=self.feature_batch_size)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, features=features)
        return features

    def run(self) -> EvaluationResult:
        lock = self._prepare_lock()
        metrics_path = self.output_dir / "metrics.json"
        if metrics_path.exists():
            metrics = _read_json(metrics_path)
            return EvaluationResult(
                score=float(metrics["slip"]),
                num_items=int(metrics["num_items"]),
                output_dir=self.output_dir,
                metrics_path=metrics_path,
            )
        self._encode()
        self._perturb()
        self._decode()
        real_paths = [item.audio_path for item in self.items]
        synth_paths = [self._decoded_path(item) for item in self.items]
        real_features = self._features("real", real_paths)
        synth_features = self._features("perturbed", synth_paths)
        print("[score] Computing Gaussian Fréchet distance.", flush=True)
        score = frechet_distance(real_features, synth_features, eps=self.settings.frechet_eps)
        metrics = {
            "schema_version": 1,
            "metric": "SLIP",
            "slip": score,
            "direction": "lower_is_better",
            "num_items": len(self.items),
            "dataset_fingerprint": lock["dataset_fingerprint"],
            "vae": self.adapter.info.to_dict(),
            "configuration": self.settings.to_dict(),
            "feature_source_fingerprint": lock["feature_source_fingerprint"],
            "runtime": lock["runtime"],
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
            },
        }
        _write_json(metrics_path, metrics)
        report = (
            f"# SLIP result\n\n"
            f"- VAE: `{self.adapter.info.name}`\n"
            f"- Items: {len(self.items)}\n"
            f"- SLIP: **{score:.8f}**\n"
            f"- Direction: lower is better\n"
            f"- Dataset fingerprint: `{lock['dataset_fingerprint']}`\n"
        )
        (self.output_dir / "report.md").write_text(report, encoding="utf-8")
        return EvaluationResult(score, len(self.items), self.output_dir, metrics_path)


def evaluate(**kwargs: Any) -> EvaluationResult:
    return SlipEvaluator(**kwargs).run()
