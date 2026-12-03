from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from slip_audio.adapters import load_adapter, load_mapping
from slip_audio.audio import load_audio, pad_waveforms
from slip_audio.data.manifest import load_manifest
from slip_audio.data.registry import download_librispeech, prepare_seedtts
from slip_audio.pipeline import SlipEvaluator
from slip_audio.settings import SLIP_SETTINGS, SlipSettings
from slip_audio.types import AudioBatch


def _nested(mapping: dict[str, Any], *keys: str, default: Any = None) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def _run_inputs(config_path: str) -> tuple[dict[str, Any], Any, str, str]:
    config = load_mapping(config_path)
    target = _nested(config, "adapter", "target")
    manifest = _nested(config, "dataset", "manifest")
    output = _nested(config, "run", "output_dir")
    required = (("adapter.target", target), ("dataset.manifest", manifest), ("run.output_dir", output))
    missing = [name for name, value in required if not value]
    if missing:
        raise ValueError(f"Missing required config fields: {', '.join(missing)}")
    adapter = load_adapter(str(target), kwargs=dict(_nested(config, "adapter", "kwargs", default={}) or {}))
    return config, adapter, str(manifest), str(output)


def resolve_device(value: str) -> str:
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if value.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {value!r}, but CUDA is unavailable.")
    return value


def command_datasets(args: argparse.Namespace) -> None:
    if args.dataset_command == "download-librispeech-pc":
        target = download_librispeech(output_dir=args.output, cache_dir=args.cache_dir)
    else:
        target = prepare_seedtts(source_root=args.source, output_dir=args.output)
    print(f"Manifest: {target}")


def command_adapter_check(args: argparse.Namespace) -> None:
    config, adapter, manifest, _ = _run_inputs(args.config)
    device = resolve_device(str(_nested(config, "runtime", "device", default="auto")))
    if args.num_items < 2:
        raise ValueError("--num-items must be at least 2.")
    items = load_manifest(manifest)[: args.num_items]
    waveforms = [load_audio(item.audio_path, adapter.info.sample_rate)[0] for item in items]
    values, lengths = pad_waveforms(waveforms)
    audio = AudioBatch(values=values, lengths=lengths, sample_rate=adapter.info.sample_rate).to(device)
    adapter.to(device).eval()
    with torch.inference_mode():
        latents = adapter.encode(audio)
        latents.validate()
        decoded = adapter.decode(latents)
        decoded.validate()
    print(
        json.dumps(
            {
                "status": "ok",
                "vae": adapter.info.to_dict(),
                "input_shape": list(audio.values.shape),
                "latent_shape": list(latents.values.shape),
                "decoded_shape": list(decoded.values.shape),
            },
            indent=2,
            sort_keys=True,
        )
    )


def command_evaluate(args: argparse.Namespace) -> None:
    config, adapter, manifest, output = _run_inputs(args.config)
    runtime = dict(_nested(config, "runtime", default={}) or {})
    result = SlipEvaluator(
        adapter=adapter,
        manifest=manifest,
        output_dir=output,
        device=resolve_device(str(runtime.get("device", "auto"))),
        encode_batch_size=int(runtime.get("encode_batch_size", 8)),
        feature_batch_size=int(runtime.get("feature_batch_size", 8)),
        neighbor_chunk_size=int(runtime.get("neighbor_chunk_size", 256)),
        local_files_only=bool(runtime.get("local_files_only", False)),
        offload_vae_during_search=bool(runtime.get("offload_vae_during_search", True)),
        settings=SlipSettings(seed=args.seed, interpolation=args.interpolation),
    ).run()
    print(f"SLIP={result.score:.8f}")
    print(f"Metrics={result.metrics_path}")


def command_report(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).expanduser().resolve()
    for name in ("report.md", "metrics.json"):
        path = run_dir / name
        if path.exists():
            print(path.read_text(encoding="utf-8"))
            return
    raise FileNotFoundError(f"No report.md or metrics.json found under {run_dir}.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="slip", description="Evaluate continuous speech VAEs with SLIP")
    commands = parser.add_subparsers(dest="command", required=True)

    datasets = commands.add_parser("datasets", help="Create an evaluation manifest")
    dataset_commands = datasets.add_subparsers(dest="dataset_command", required=True)
    download = dataset_commands.add_parser(
        "download-librispeech-pc",
        help="Download the fixed LibriSpeech-PC benchmark",
    )
    download.add_argument("--output", required=True)
    download.add_argument("--cache-dir")
    download.set_defaults(func=command_datasets)
    seedtts = dataset_commands.add_parser("prepare-seedtts", help="Prepare an extracted SeedTTS-Eval dataset")
    seedtts.add_argument("--source", required=True)
    seedtts.add_argument("--output", required=True)
    seedtts.set_defaults(func=command_datasets)

    check = commands.add_parser("check-adapter", help="Run a small encode/decode check")
    check.add_argument("config")
    check.add_argument("--num-items", type=int, default=2)
    check.set_defaults(func=command_adapter_check)

    evaluate = commands.add_parser("evaluate", help="Run or resume SLIP")
    evaluate.add_argument("config")
    evaluate.add_argument(
        "--interpolation",
        choices=("framewise", "trajectory"),
        default="framewise",
        help="Slerp angle scope (default: %(default)s). Use trajectory to resume older benchmark runs.",
    )
    evaluate.add_argument(
        "--seed",
        type=int,
        default=SLIP_SETTINGS.seed,
        help="Base neighbor-sampling seed (default: %(default)s).",
    )
    evaluate.set_defaults(func=command_evaluate)

    report = commands.add_parser("report", help="Print a completed result")
    report.add_argument("run_dir")
    report.set_defaults(func=command_report)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
