from __future__ import annotations

from pathlib import Path

import pytest

from slip_audio.data.manifest import load_manifest
from slip_audio.data.registry import _RowRef, _Target, _normalize_transcript, _resolve_targets, prepare_seedtts


def test_normalize_transcript_matches_f5_punctuation_and_case() -> None:
    assert _normalize_transcript('Miss Milner\'s health is not good"!') == "MISS MILNER S HEALTH IS NOT GOOD"


def test_resolve_targets_supports_exact_and_unambiguous_fuzzy_matches(tmp_path: Path) -> None:
    shard = tmp_path / "test.parquet"
    answers = ["THE QUICK BROWN FOX", "A SLIGHTLY CHANGED SENTENCE", "UNRELATED"]
    locations = [(shard, index) for index in range(len(answers))]
    targets = [
        _Target("exact", "The quick brown fox."),
        _Target("fuzzy", "A slightly changed sentences."),
    ]
    resolved = _resolve_targets(targets, answers, locations, fuzzy_threshold=0.90)
    assert resolved["exact"] == _RowRef(shard, 0, "exact", 1.0)
    assert resolved["fuzzy"].row_index == 1
    assert resolved["fuzzy"].match_kind == "fuzzy"


def test_resolve_targets_rejects_ambiguous_exact_match(tmp_path: Path) -> None:
    shard = tmp_path / "test.parquet"
    with pytest.raises(RuntimeError, match="Ambiguous exact"):
        _resolve_targets(
            [_Target("item", "same text")],
            ["same text", "SAME TEXT"],
            [(shard, 0), (shard, 1)],
        )


def test_prepare_seedtts_writes_bilingual_manifest(tmp_path: Path) -> None:
    source = tmp_path / "seedtts"
    expected = []
    for split in ("en", "zh"):
        split_dir = source / split
        wav_dir = split_dir / "wavs"
        wav_dir.mkdir(parents=True)
        rows = []
        for index in range(2):
            item_id = f"{split}-item-{index}"
            (wav_dir / f"{item_id}.wav").write_bytes(b"test")
            rows.append(f"{item_id}|prompt|text|answer")
            expected.append((f"{split}/{item_id}", split))
        (split_dir / "meta.lst").write_text("\n".join(rows) + "\n", encoding="utf-8")

    manifest = prepare_seedtts(source_root=source, output_dir=tmp_path / "prepared")
    items = load_manifest(manifest)
    assert [(item.id, item.split) for item in items] == expected
