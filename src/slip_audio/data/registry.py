from __future__ import annotations

import csv
import difflib
import hashlib
import io
import json
import re
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from slip_audio.data.manifest import AudioItem, write_manifest


LIBRISPEECH_DATASET_ID = "AudioLLMs/librispeech_test_clean"
LIBRISPEECH_DATASET_REVISION = "80ac8624e83d495d4bb9313dbb311b57ea13b4da"
LIBRISPEECH_NUM_ROWS = 2617
LIBRISPEECH_PC_LIST_URL = (
    "https://raw.githubusercontent.com/SWivid/F5-TTS/main/"
    "data/librispeech_pc_test_clean_cross_sentence.lst"
)
LIBRISPEECH_PC_LIST_SHA256 = "09811d521effa4eeb1da655f7379de97343b2f5ea86d829ec7ccb8656758a10f"


@dataclass(frozen=True)
class _Target:
    item_id: str
    text: str


@dataclass(frozen=True)
class _RowRef:
    parquet_path: Path
    row_index: int
    match_kind: str
    similarity: float


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_metadata(output_dir: Path, payload: dict[str, Any]) -> None:
    (output_dir / "dataset.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _normalize_transcript(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(text)).upper()
    normalized = re.sub(r"[^A-Z0-9]+", " ", normalized)
    return " ".join(normalized.split())


def _download_pc_targets(output_dir: Path) -> list[_Target]:
    list_path = output_dir / "librispeech_pc_test_clean_cross_sentence.lst"
    if not list_path.exists():
        try:
            urllib.request.urlretrieve(LIBRISPEECH_PC_LIST_URL, list_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to download the pinned F5-TTS list from {LIBRISPEECH_PC_LIST_URL}.") from exc
    actual = _sha256(list_path)
    if actual != LIBRISPEECH_PC_LIST_SHA256:
        raise RuntimeError(
            f"F5-TTS list checksum mismatch: expected={LIBRISPEECH_PC_LIST_SHA256} actual={actual}. "
            "Refusing to create a different dataset under the librispeech-pc-v1 name."
        )
    targets = []
    with list_path.open("r", encoding="utf-8", newline="") as handle:
        for line_number, row in enumerate(csv.reader(handle, delimiter="\t"), start=1):
            if not row:
                continue
            if len(row) != 6:
                raise ValueError(f"Invalid F5-TTS list row {line_number}: expected 6 fields, got {len(row)}.")
            targets.append(_Target(item_id=str(row[3]).strip(), text=str(row[5]).strip()))
    ids = [target.item_id for target in targets]
    if len(ids) != 1127 or len(set(ids)) != 1127:
        raise RuntimeError(f"Expected 1127 unique LibriSpeech-PC target ids, got {len(ids)} rows.")
    return targets


def _download_parquet(cache_dir: str | Path | None) -> list[Path]:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError("Dataset preparation requires: pip install 'slip-audio[datasets]'.") from exc

    root = Path(
        snapshot_download(
            repo_id=LIBRISPEECH_DATASET_ID,
            repo_type="dataset",
            revision=LIBRISPEECH_DATASET_REVISION,
            allow_patterns=["data/*.parquet"],
            cache_dir=str(Path(cache_dir).expanduser().resolve()) if cache_dir else None,
        )
    )
    paths = sorted((root / "data").glob("*.parquet"))
    if not paths:
        raise RuntimeError(f"No Parquet shards found in the pinned {LIBRISPEECH_DATASET_ID} snapshot: {root}")
    return paths


def _index_answers(parquet_paths: list[Path]) -> tuple[list[str], list[tuple[Path, int]]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Dataset preparation requires: pip install 'slip-audio[datasets]'.") from exc

    answers: list[str] = []
    locations: list[tuple[Path, int]] = []
    for parquet_path in parquet_paths:
        table = pq.read_table(parquet_path, columns=["answer"])
        shard_answers = [str(value) for value in table.column("answer").to_pylist()]
        answers.extend(shard_answers)
        locations.extend((parquet_path, index) for index in range(len(shard_answers)))
    if len(answers) != LIBRISPEECH_NUM_ROWS:
        raise RuntimeError(
            f"Pinned {LIBRISPEECH_DATASET_ID} should contain {LIBRISPEECH_NUM_ROWS} rows, got {len(answers)}."
        )
    return answers, locations


def _resolve_targets(
    targets: list[_Target],
    answers: list[str],
    locations: list[tuple[Path, int]],
    *,
    fuzzy_threshold: float = 0.94,
) -> dict[str, _RowRef]:
    normalized_answers = [_normalize_transcript(answer) for answer in answers]
    exact_index: dict[str, list[int]] = {}
    for index, normalized in enumerate(normalized_answers):
        exact_index.setdefault(normalized, []).append(index)

    resolved: dict[str, _RowRef] = {}
    missing: list[_Target] = []
    used_indices: set[int] = set()
    for target in targets:
        candidates = exact_index.get(_normalize_transcript(target.text), [])
        candidates = [index for index in candidates if index not in used_indices]
        if len(candidates) == 1:
            index = candidates[0]
            parquet_path, row_index = locations[index]
            resolved[target.item_id] = _RowRef(parquet_path, row_index, "exact", 1.0)
            used_indices.add(index)
        elif len(candidates) > 1:
            raise RuntimeError(f"Ambiguous exact transcript match for {target.item_id!r}: {len(candidates)} rows.")
        else:
            missing.append(target)

    for target in missing:
        normalized = _normalize_transcript(target.text)
        ranked = sorted(
            (
                (difflib.SequenceMatcher(None, normalized, candidate).ratio(), index)
                for index, candidate in enumerate(normalized_answers)
                if index not in used_indices
            ),
            reverse=True,
        )
        if not ranked or ranked[0][0] < fuzzy_threshold:
            best = ranked[0][0] if ranked else -1.0
            raise RuntimeError(
                f"No transcript match for {target.item_id!r}; best similarity={best:.4f}, "
                f"required={fuzzy_threshold:.4f}."
            )
        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.02:
            raise RuntimeError(
                f"Ambiguous fuzzy match for {target.item_id!r}: "
                f"best={ranked[0][0]:.4f}, second={ranked[1][0]:.4f}."
            )
        similarity, index = ranked[0]
        parquet_path, row_index = locations[index]
        resolved[target.item_id] = _RowRef(parquet_path, row_index, "fuzzy", similarity)
        used_indices.add(index)
    return resolved


def _write_audio_bytes(audio_bytes: bytes, output_path: Path) -> None:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ImportError("Dataset preparation requires: pip install 'slip-audio[datasets]'.") from exc

    audio, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1, keepdims=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, audio, sample_rate, subtype="PCM_16")


def _extract_audio(
    row_ids: list[tuple[str, _RowRef]],
    *,
    audio_dir: Path,
) -> None:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Dataset preparation requires: pip install 'slip-audio[datasets]'.") from exc

    by_shard: dict[Path, dict[int, str]] = {}
    for item_id, row in row_ids:
        by_shard.setdefault(row.parquet_path, {})[row.row_index] = item_id
    for parquet_path, needed in sorted(by_shard.items()):
        offset = 0
        for batch in pq.ParquetFile(parquet_path).iter_batches(columns=["context"], batch_size=32):
            contexts = batch.column(0).to_pylist()
            for batch_index, context in enumerate(contexts):
                item_id = needed.get(offset + batch_index)
                if item_id is None:
                    continue
                output_path = audio_dir / f"{item_id}.wav"
                if output_path.exists():
                    continue
                audio_bytes = context.get("bytes") if isinstance(context, dict) else None
                if not audio_bytes:
                    raise RuntimeError(f"Missing embedded audio bytes in {parquet_path} row {offset + batch_index}.")
                _write_audio_bytes(audio_bytes, output_path)
            offset += len(contexts)


def download_librispeech(
    *,
    output_dir: str | Path,
    cache_dir: str | Path | None = None,
) -> Path:
    output = Path(output_dir).expanduser().resolve()
    audio_dir = output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    parquet_paths = _download_parquet(cache_dir)
    answers, locations = _index_answers(parquet_paths)

    targets = _download_pc_targets(output)
    resolved = _resolve_targets(targets, answers, locations)
    row_ids = [(target.item_id, resolved[target.item_id]) for target in targets]
    fuzzy_matches = [
        {"id": item_id, "similarity": row.similarity}
        for item_id, row in row_ids
        if row.match_kind == "fuzzy"
    ]

    _extract_audio(row_ids, audio_dir=audio_dir)
    items = [AudioItem(id=item_id, audio_path=audio_dir / f"{item_id}.wav", split="test") for item_id, _ in row_ids]
    manifest_path = write_manifest(items, output / "manifest.jsonl", relative_paths=True)
    _write_metadata(
        output,
        {
            "name": "librispeech-pc-v1",
            "num_items": len(items),
            "source": LIBRISPEECH_DATASET_ID,
            "source_revision": LIBRISPEECH_DATASET_REVISION,
            "license": "CC-BY-4.0",
            "selection_list": LIBRISPEECH_PC_LIST_URL,
            "selection_list_sha256": LIBRISPEECH_PC_LIST_SHA256,
            "fuzzy_matches": fuzzy_matches,
        },
    )
    return manifest_path


def prepare_seedtts(*, source_root: str | Path, output_dir: str | Path) -> Path:
    """Create a manifest for an extracted SeedTTS-Eval directory without copying audio."""

    source = Path(source_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    items: list[AudioItem] = []

    for split in ("en", "zh"):
        meta_path = source / split / "meta.lst"
        wav_dir = source / split / "wavs"
        if not meta_path.is_file() or not wav_dir.is_dir():
            raise FileNotFoundError(f"Expected {meta_path} and {wav_dir} in SeedTTS-Eval.")
        for line_number, line in enumerate(meta_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            fields = line.split("|")
            if len(fields) < 4:
                raise ValueError(f"Invalid SeedTTS metadata row {meta_path}:{line_number}.")
            item_id = fields[0].strip()
            wav_path = (wav_dir / f"{item_id}.wav").resolve()
            if not wav_path.is_file():
                raise FileNotFoundError(f"SeedTTS audio not found: {wav_path}")
            items.append(AudioItem(id=f"{split}/{item_id}", audio_path=wav_path, split=split))

    manifest_path = write_manifest(items, output / "manifest.jsonl", relative_paths=False)
    _write_metadata(
        output,
        {
            "name": "seedtts-eval-v1",
            "num_items": len(items),
            "source": "https://github.com/BytedanceSpeech/seed-tts-eval",
            "audio_copied": False,
        },
    )
    return manifest_path
