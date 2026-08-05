from pathlib import Path

from slip_audio.data.manifest import AudioItem, manifest_fingerprint


def test_manifest_fingerprint_includes_row_order(tmp_path: Path) -> None:
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    items = [
        AudioItem(id="first", audio_path=first, split="test"),
        AudioItem(id="second", audio_path=second, split="test"),
    ]
    assert manifest_fingerprint(items) != manifest_fingerprint(list(reversed(items)))
