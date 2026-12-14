"""Unit tests for VoiceBankStore CRUD, POSIX path validation, and Zip Slip security."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from cine_pipeline.schemas import VoiceBankEntry, VoiceBankManifest, VoiceEntryType
from cine_pipeline.voice_bank import VoiceBankStore


def _make_entry(
    entry_id: str,
    *,
    entry_type: VoiceEntryType = VoiceEntryType.CAST,
    is_rumor: bool = False,
) -> VoiceBankEntry:
    folder = "archetypes" if entry_type == VoiceEntryType.ARCHETYPE else "cast"
    return VoiceBankEntry(
        id=entry_id,
        display_name=f"Actor {entry_id}",
        entry_type=entry_type,
        is_rumor=is_rumor,
        gender="male",
        age_group="adult",
        ru_ref_wav=f"{folder}/{entry_id}/ru_ref.wav",
        ru_ref_text="Тестовая реплика для дубляжа.",
        en_voiceprint_npy=f"{folder}/{entry_id}/en_voiceprint.npy"
        if entry_type == VoiceEntryType.CAST
        else None,
    )


def test_voice_bank_store_crud_and_entry_type_filtering(tmp_path: Path) -> None:
    store = VoiceBankStore(tmp_path / "voice_bank")
    assert store.load_manifest().entries == []

    cast_entry = _make_entry("hero")
    arch_entry = _make_entry("male_adult_01", entry_type=VoiceEntryType.ARCHETYPE)

    store.upsert_entry(cast_entry)
    store.upsert_entry(arch_entry)

    assert len(store.list_entries()) == 2
    assert [e.id for e in store.list_entries(VoiceEntryType.CAST)] == ["hero"]
    assert [e.id for e in store.list_entries("archetype")] == ["male_adult_01"]
    assert store.get_entry("hero") is not None
    assert store.get_entry("missing") is None

    updated = cast_entry.model_copy(update={"is_rumor": True})
    store.upsert_entry(updated)
    fetched = store.get_entry("hero")
    assert fetched is not None and fetched.is_rumor is True

    wav_file = store.resolve_asset_path(cast_entry.ru_ref_wav)
    wav_file.parent.mkdir(parents=True, exist_ok=True)
    wav_file.write_bytes(b"RIFF")

    assert store.delete_entry("hero", delete_files=True) is True
    assert store.delete_entry("hero") is False
    assert not wav_file.exists()


def test_voice_bank_export_excludes_secrets_and_import_roundtrips(tmp_path: Path) -> None:
    src_root = tmp_path / "src_bank"
    store = VoiceBankStore(src_root)
    entry = _make_entry("hero")
    (src_root / "cast" / "hero").mkdir(parents=True, exist_ok=True)
    (src_root / "cast" / "hero" / "ru_ref.wav").write_bytes(b"WAVDATA")
    (src_root / "cast" / "hero" / "en_voiceprint.npy").write_bytes(b"NPYDATA")
    # Secret files placed inside bank directories MUST be excluded from export ZIPs.
    (src_root / ".env").write_text("SECRET=123\n", encoding="utf-8")
    (src_root / "cast" / ".secrets.json").write_text(
        '{"OPENAI_API_KEY": "sk-test"}\n',
        encoding="utf-8",
    )
    (src_root / "cast" / "hero" / ".env").write_text("LEAK=nope\n", encoding="utf-8")
    store.upsert_entry(entry)

    zip_path = tmp_path / "pack.zip"
    store.export_zip(zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
    assert "manifest.json" in names
    assert "cast/hero/ru_ref.wav" in names
    assert "cast/hero/en_voiceprint.npy" in names
    assert all(".env" not in n and ".secrets.json" not in n for n in names)
    assert all("\\" not in n for n in names)

    dst_store = VoiceBankStore(tmp_path / "dst_bank")
    existing = _make_entry("arch_1", entry_type=VoiceEntryType.ARCHETYPE)
    (tmp_path / "dst_bank" / "archetypes" / "arch_1").mkdir(parents=True, exist_ok=True)
    (tmp_path / "dst_bank" / "archetypes" / "arch_1" / "ru_ref.wav").write_bytes(b"ARCH")
    dst_store.upsert_entry(existing)

    merged = dst_store.import_zip(zip_path, merge=True)
    assert {e.id for e in merged.entries} == {"arch_1", "hero"}
    assert (tmp_path / "dst_bank" / "cast" / "hero" / "ru_ref.wav").read_bytes() == b"WAVDATA"

    replaced = dst_store.import_zip(zip_path, merge=False)
    assert [e.id for e in replaced.entries] == ["hero"]
    assert not (tmp_path / "dst_bank" / "archetypes" / "arch_1").exists()


@pytest.mark.parametrize(
    "evil_name",
    [
        "../../evil.txt",
        "cast/../../../evil.txt",
        r"cast\..\..\evil.txt",
        "/abs/evil.txt",
        "C:/evil.txt",
        "cast/hero/.env",
        "cast/.secrets.json",
        "unexpected_dir/file.wav",
    ],
)
def test_import_zip_rejects_zip_slip_and_preserves_existing_bank(
    tmp_path: Path,
    evil_name: str,
) -> None:
    bank_dir = tmp_path / "bank"
    store = VoiceBankStore(bank_dir)
    existing = _make_entry("keep_me")
    (bank_dir / "cast" / "keep_me").mkdir(parents=True, exist_ok=True)
    (bank_dir / "cast" / "keep_me" / "ru_ref.wav").write_bytes(b"SAFE")
    store.upsert_entry(existing)

    bad_zip = tmp_path / "bad.zip"
    manifest = VoiceBankManifest(entries=[_make_entry("new_one")])
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("manifest.json", manifest.model_dump_json())
        zf.writestr(evil_name, "pwned")

    with pytest.raises(ValueError):
        store.import_zip(bad_zip, merge=False)

    # Critical safety invariant: existing bank must remain completely intact!
    assert (bank_dir / "cast" / "keep_me" / "ru_ref.wav").read_bytes() == b"SAFE"
    assert [e.id for e in store.list_entries()] == ["keep_me"]


def test_import_zip_rejects_symlink_entries_before_clearing(tmp_path: Path) -> None:
    bank_dir = tmp_path / "bank"
    store = VoiceBankStore(bank_dir)
    existing = _make_entry("keep_me")
    (bank_dir / "cast" / "keep_me").mkdir(parents=True, exist_ok=True)
    (bank_dir / "cast" / "keep_me" / "ru_ref.wav").write_bytes(b"SAFE")
    store.upsert_entry(existing)

    symlink_zip = tmp_path / "symlink.zip"
    manifest = VoiceBankManifest(entries=[_make_entry("evil_sym")])
    with zipfile.ZipFile(symlink_zip, "w") as zf:
        zf.writestr("manifest.json", manifest.model_dump_json())
        info = zipfile.ZipInfo("cast/evil_sym/ru_ref.wav")
        info.create_system = 3  # Unix
        info.external_attr = 0o120777 << 16  # S_IFLNK
        zf.writestr(info, "/etc/passwd")

    with pytest.raises(ValueError, match="Symlink"):
        store.import_zip(symlink_zip, merge=False)

    assert (bank_dir / "cast" / "keep_me" / "ru_ref.wav").read_bytes() == b"SAFE"
    assert [e.id for e in store.list_entries()] == ["keep_me"]


def test_voice_bank_validate_references_detects_abrupt_cut_and_passes_real_bank(
    tmp_path: Path,
) -> None:
    import wave

    import numpy as np

    store = VoiceBankStore(tmp_path / "vb")
    bad_wav = store.archetypes_dir / "bad" / "ru_ref.wav"
    bad_wav.parent.mkdir(parents=True, exist_ok=True)
    sr = 24000
    t = np.arange(int(2.0 * sr), dtype=np.float32) / float(sr)
    pcm = (0.3 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(bad_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    store.upsert_entry(
        VoiceBankEntry(
            id="bad_ref",
            display_name="Bad Ref",
            entry_type=VoiceEntryType.ARCHETYPE,
            ru_ref_wav="archetypes/bad/ru_ref.wav",
            ru_ref_text="Обрубленный текст",
        )
    )
    issues = store.validate_references()
    assert "bad_ref" in issues
    assert "abrupt_tail_cut" in issues["bad_ref"]
    assert "missing_terminal_punctuation" in issues["bad_ref"]

    # Real project voice bank must pass with zero warnings
    real_vb = Path(__file__).resolve().parents[2] / "assets" / "voice_bank"
    if (real_vb / "manifest.json").is_file():
        assert VoiceBankStore(real_vb).validate_references() == {}
