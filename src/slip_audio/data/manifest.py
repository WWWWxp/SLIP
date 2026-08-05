from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


AUDIO_SUFFIXES = {".flac", ".mp3", ".ogg", ".wav"}


@dataclass(frozen=True)
class AudioItem:
    id: str
    audio_path: Path
    split: str = "default"

    def to_dict(self, *, relative_to: Path | None = None) -> dict[str, Any]:
        path = self.audio_path
        if relative_to is not None:
            try:
                path = path.relative_to(relative_to)
            except ValueError:
                pass
        return {"id": self.id, "audio_path": str(path), "split": self.split}


def artifact_name(item_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(item_id)).strip("._") or "item"
    digest = hashlib.sha256(str(item_id).encode("utf-8")).hexdigest()[:10]
    return f"{safe[:80]}-{digest}"


def _validate_items(items: list[AudioItem]) -> list[AudioItem]:
    if not items:
        raise ValueError("Audio manifest is empty.")
    seen = set()
    for item in items:
        if not item.id.strip():
            raise ValueError("Manifest item id must not be empty.")
        if item.id in seen:
            raise ValueError(f"Duplicate manifest id: {item.id!r}.")
        seen.add(item.id)
        if not item.audio_path.is_file():
            raise FileNotFoundError(f"Manifest audio file not found for {item.id!r}: {item.audio_path}")
        if not item.split.strip():
            raise ValueError(f"Manifest split must not be empty for {item.id!r}.")
    split_counts: dict[str, int] = {}
    for item in items:
        split_counts[item.split] = split_counts.get(item.split, 0) + 1
    too_small = {split: count for split, count in split_counts.items() if count < 2}
    if too_small:
        raise ValueError(f"Every split needs at least two utterances for neighbor search; too small: {too_small}.")
    return items


def load_manifest(path: str | Path) -> list[AudioItem]:
    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Manifest not found: {source}")
    items = []
    for line_number, raw_line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {source}:{line_number}: {exc}") from exc
        audio_path = Path(str(payload["audio_path"])).expanduser()
        if not audio_path.is_absolute():
            audio_path = (source.parent / audio_path).resolve()
        items.append(
            AudioItem(
                id=str(payload["id"]),
                audio_path=audio_path,
                split=str(payload.get("split") or "default"),
            )
        )
    return _validate_items(items)


def write_manifest(items: list[AudioItem], path: str | Path, *, relative_paths: bool = True) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    items = _validate_items(items)
    relative_to = target.parent if relative_paths else None
    lines = [json.dumps(item.to_dict(relative_to=relative_to), ensure_ascii=False, sort_keys=True) for item in items]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def scan_audio_folder(root: str | Path, *, split: str = "default") -> list[AudioItem]:
    directory = Path(root).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(f"Audio folder not found: {directory}")
    paths = sorted(path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES)
    items = [
        AudioItem(id=path.relative_to(directory).with_suffix("").as_posix(), audio_path=path, split=split)
        for path in paths
    ]
    return _validate_items(items)


def manifest_fingerprint(items: list[AudioItem]) -> str:
    digest = hashlib.sha256()
    # Order affects batching and is therefore part of the reproducible run identity.
    for index, item in enumerate(items):
        digest.update(str(index).encode("ascii"))
        digest.update(b"\0")
        digest.update(item.split.encode("utf-8"))
        digest.update(b"\0")
        digest.update(item.id.encode("utf-8"))
        digest.update(b"\0")
        stat = item.audio_path.stat()
        digest.update(str(stat.st_size).encode("ascii"))
        with item.audio_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()
