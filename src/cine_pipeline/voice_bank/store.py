"""Voice bank storage, manifest CRUD, and Zip-Slip-safe archive import/export."""

from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from cine_pipeline.config import validate_path_within_root
from cine_pipeline.providers.tts import (
    MAX_F5_REF_DURATION_SEC,
    check_reference_tail_integrity,
)
from cine_pipeline.schemas import (
    VoiceBankEntry,
    VoiceBankManifest,
    VoiceEntryType,
    validate_relative_posix_path,
)
from cine_pipeline.secrets_store import is_secret_file

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_ALLOWED_ARCHIVE_TOP_DIRS: frozenset[str] = frozenset({"cast", "archetypes"})


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _has_secret_segment(rel_posix: str) -> bool:
    if is_secret_file(rel_posix):
        return True
    return any(is_secret_file(part) for part in PurePosixPath(rel_posix).parts)


def _assert_no_symlink_components(rel_posix: str, root: Path) -> None:
    cursor = root
    for part in PurePosixPath(rel_posix).parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"Symlink path component is not permitted: '{rel_posix}'")


def _validate_archive_entry_name(raw_name: str, *, is_dir: bool) -> str:
    """Validate a ZIP member path against Zip Slip, symlinks, and secret files."""
    if not raw_name or "\x00" in raw_name:
        raise ValueError("Archive entry name is empty or contains null byte")
    if "\\" in raw_name:
        raise ValueError(f"Archive entry must use POSIX slashes, got: '{raw_name}'")
    if raw_name.startswith("/") or _DRIVE_PREFIX_RE.match(raw_name):
        raise ValueError(f"Archive entry must be relative, got: '{raw_name}'")

    trimmed = raw_name.rstrip("/") if is_dir else raw_name
    if not trimmed:
        raise ValueError("Archive entry must not be root '/'")

    parts = trimmed.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Archive entry contains unsafe segment: '{raw_name}'")

    cleaned = validate_relative_posix_path(trimmed)
    if _has_secret_segment(cleaned):
        raise ValueError(f"Secret file is forbidden in voice bank archive: '{cleaned}'")

    top = parts[0]
    if is_dir:
        if top not in _ALLOWED_ARCHIVE_TOP_DIRS:
            raise ValueError(f"Unsupported archive directory '{cleaned}'")
    else:
        if cleaned != "manifest.json" and top not in _ALLOWED_ARCHIVE_TOP_DIRS:
            raise ValueError(f"Archive file outside allowed voice bank structure: '{cleaned}'")

    return cleaned


class VoiceBankStore:
    """Manages `assets/voice_bank/` (`manifest.json`, `cast/`, `archetypes/`)."""

    def __init__(self, root_dir: Path = Path("assets/voice_bank")) -> None:
        self.root_dir = root_dir

    @property
    def manifest_path(self) -> Path:
        return self.root_dir / "manifest.json"

    @property
    def cast_dir(self) -> Path:
        return self.root_dir / "cast"

    @property
    def archetypes_dir(self) -> Path:
        return self.root_dir / "archetypes"

    def ensure_dirs(self) -> None:
        """Ensure `root_dir`, `cast/`, and `archetypes/` exist."""
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.cast_dir.mkdir(parents=True, exist_ok=True)
        self.archetypes_dir.mkdir(parents=True, exist_ok=True)

    def resolve_asset_path(self, rel_posix: str) -> Path:
        """Validate *rel_posix* and return its safe resolved path inside `root_dir`."""
        cleaned = validate_relative_posix_path(rel_posix)
        if _has_secret_segment(cleaned):
            raise ValueError(f"Secret file reference is not permitted: '{cleaned}'")
        _assert_no_symlink_components(cleaned, self.root_dir)
        return validate_path_within_root(cleaned, self.root_dir)

    def _validate_entry_paths(self, entry: VoiceBankEntry) -> None:
        self.resolve_asset_path(entry.ru_ref_wav)
        if entry.en_voiceprint_npy is not None:
            self.resolve_asset_path(entry.en_voiceprint_npy)
        if entry.face_embedding_npy is not None:
            self.resolve_asset_path(entry.face_embedding_npy)
        for img_path in entry.face_ref_images:
            self.resolve_asset_path(img_path)

    def load_manifest(self) -> VoiceBankManifest:
        """Load and validate `manifest.json`, or return an empty manifest if absent."""
        if not self.manifest_path.exists():
            return VoiceBankManifest()
        manifest = VoiceBankManifest.model_validate_json(
            self.manifest_path.read_text(encoding="utf-8")
        )
        for entry in manifest.entries:
            self._validate_entry_paths(entry)
        return manifest

    def validate_references(
        self,
        *,
        max_duration_sec: float = MAX_F5_REF_DURATION_SEC,
    ) -> dict[str, list[str]]:
        """Validate reference WAV duration, tail silence, and `ru_ref_text` for all entries."""
        manifest = self.load_manifest()
        issues_by_id: dict[str, list[str]] = {}
        for entry in manifest.entries:
            entry_issues: list[str] = []
            clean_text = entry.ru_ref_text.strip()
            if not clean_text:
                entry_issues.append("empty_ref_text")
            elif clean_text[-1] not in ".?!…":
                entry_issues.append("missing_terminal_punctuation")

            wav_path = self.resolve_asset_path(entry.ru_ref_wav)
            entry_issues.extend(
                check_reference_tail_integrity(wav_path, max_duration_sec=max_duration_sec)
            )
            if entry_issues:
                issues_by_id[entry.id] = entry_issues
        return issues_by_id

    def save_manifest(self, manifest: VoiceBankManifest) -> VoiceBankManifest:
        """Validate all paths and atomically write `manifest.json`."""
        self.ensure_dirs()
        for entry in manifest.entries:
            self._validate_entry_paths(entry)
        updated = manifest.model_copy(update={"updated_at": datetime.now(UTC)})
        _atomic_write_text(self.manifest_path, updated.model_dump_json(indent=2) + "\n")
        return updated

    def list_entries(
        self,
        entry_type: VoiceEntryType | str | None = None,
    ) -> list[VoiceBankEntry]:
        """Return manifest entries, optionally filtered by `cast` or `archetype`."""
        manifest = self.load_manifest()
        if entry_type is None:
            return list(manifest.entries)
        expected = VoiceEntryType(entry_type)
        return [entry for entry in manifest.entries if entry.entry_type == expected]

    def get_entry(self, entry_id: str) -> VoiceBankEntry | None:
        """Return a single `VoiceBankEntry` by ID, or None if not found."""
        manifest = self.load_manifest()
        for entry in manifest.entries:
            if entry.id == entry_id:
                return entry
        return None

    def upsert_entry(self, entry: VoiceBankEntry) -> VoiceBankEntry:
        """Insert or update *entry* in `manifest.json` atomically."""
        self._validate_entry_paths(entry)
        manifest = self.load_manifest()
        entries = list(manifest.entries)
        for idx, existing in enumerate(entries):
            if existing.id == entry.id:
                entries[idx] = entry
                break
        else:
            entries.append(entry)
        self.save_manifest(manifest.model_copy(update={"entries": entries}))
        return entry

    def delete_entry(self, entry_id: str, *, delete_files: bool = False) -> bool:
        """Delete *entry_id* from `manifest.json`; optionally remove referenced asset files."""
        manifest = self.load_manifest()
        target_entry: VoiceBankEntry | None = None
        remaining: list[VoiceBankEntry] = []
        for entry in manifest.entries:
            if entry.id == entry_id:
                target_entry = entry
            else:
                remaining.append(entry)

        if target_entry is None:
            return False

        self.save_manifest(manifest.model_copy(update={"entries": remaining}))

        if delete_files:
            candidate_rels: list[str] = [
                target_entry.ru_ref_wav,
                *target_entry.face_ref_images,
            ]
            if target_entry.en_voiceprint_npy is not None:
                candidate_rels.append(target_entry.en_voiceprint_npy)
            if target_entry.face_embedding_npy is not None:
                candidate_rels.append(target_entry.face_embedding_npy)
            for rel in candidate_rels:
                target_path = self.resolve_asset_path(rel)
                if target_path.is_file():
                    target_path.unlink(missing_ok=True)
        return True

    def export_zip(self, output_zip_path: Path) -> Path:
        """Export `manifest.json`, `cast/`, and `archetypes/` as a clean POSIX ZIP archive."""
        manifest = self.load_manifest()
        root_resolved = self.root_dir.resolve()

        files_to_pack: list[tuple[Path, str]] = []
        for folder_name in ("cast", "archetypes"):
            folder = self.root_dir / folder_name
            if not folder.exists() or folder.is_symlink():
                continue
            for item in sorted(folder.rglob("*"), key=lambda p: p.as_posix()):
                if item.is_symlink() or not item.is_file():
                    continue
                if is_secret_file(item) or item.name.endswith(".tmp"):
                    continue
                resolved_item = item.resolve()
                if not resolved_item.is_relative_to(root_resolved):
                    continue
                rel_posix = resolved_item.relative_to(root_resolved).as_posix()
                if _has_secret_segment(rel_posix):
                    continue
                validate_relative_posix_path(rel_posix)
                files_to_pack.append((resolved_item, rel_posix))

        output_zip_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(output_zip_path.parent),
            prefix=f".{output_zip_path.name}.",
            suffix=".tmp",
        )
        os.close(fd)
        tmp_zip = Path(tmp_name)
        try:
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("manifest.json", manifest.model_dump_json(indent=2) + "\n")
                for src_path, arcname in files_to_pack:
                    zf.write(src_path, arcname=arcname)
            os.replace(tmp_zip, output_zip_path)
        except Exception:
            if tmp_zip.exists():
                tmp_zip.unlink(missing_ok=True)
            raise
        return output_zip_path

    def import_zip(self, zip_path: Path, *, merge: bool = True) -> VoiceBankManifest:
        """Validate and import a voice bank ZIP archive safely (`merge=True` or replace)."""
        if not zip_path.exists():
            raise FileNotFoundError(f"Voice bank archive not found: {zip_path.as_posix()}")

        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = zf.infolist()
            validated_files: list[tuple[zipfile.ZipInfo, str]] = []
            manifest_info: zipfile.ZipInfo | None = None

            # Phase 1: Inspect every ZIP header before touching disk or extracting anything.
            for info in infos:
                unix_mode = (info.external_attr >> 16) & 0xFFFF
                if stat.S_ISLNK(unix_mode):
                    raise ValueError(f"Symlink entry forbidden in archive: '{info.filename}'")

                is_dir = info.is_dir()
                cleaned = _validate_archive_entry_name(info.filename, is_dir=is_dir)
                validate_path_within_root(cleaned, self.root_dir)
                if is_dir:
                    continue
                if cleaned == "manifest.json":
                    manifest_info = info
                else:
                    validated_files.append((info, cleaned))

            if manifest_info is None:
                raise ValueError("Voice bank archive is missing required 'manifest.json'")

            # Phase 2: Validate manifest.json via Pydantic and stream files into staging dir.
            raw_manifest = zf.read(manifest_info).decode("utf-8")
            incoming_manifest = VoiceBankManifest.model_validate_json(raw_manifest)
            for entry in incoming_manifest.entries:
                self._validate_entry_paths(entry)

            with tempfile.TemporaryDirectory() as tmp_dir_str:
                staging_root = Path(tmp_dir_str)
                for info, cleaned in validated_files:
                    staged_path = validate_path_within_root(cleaned, staging_root)
                    staged_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, staged_path.open("wb") as dst:
                        shutil.copyfileobj(src, dst)

                # Phase 3: Commit only after 100% validation & staging succeed.
                if merge:
                    existing_manifest = self.load_manifest()
                else:
                    existing_manifest = None
                    for folder in (self.cast_dir, self.archetypes_dir):
                        if folder.exists():
                            shutil.rmtree(folder)

                self.ensure_dirs()
                for _info, cleaned in validated_files:
                    staged_src = validate_path_within_root(cleaned, staging_root)
                    dest_path = self.resolve_asset_path(cleaned)
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(staged_src, dest_path)

                if merge and existing_manifest is not None:
                    merged_entries = list(existing_manifest.entries)
                    index_by_id = {entry.id: idx for idx, entry in enumerate(merged_entries)}
                    for entry in incoming_manifest.entries:
                        if entry.id in index_by_id:
                            merged_entries[index_by_id[entry.id]] = entry
                        else:
                            index_by_id[entry.id] = len(merged_entries)
                            merged_entries.append(entry)
                    final_manifest = VoiceBankManifest(
                        version=max(existing_manifest.version, incoming_manifest.version),
                        entries=merged_entries,
                    )
                else:
                    final_manifest = incoming_manifest

                return self.save_manifest(final_manifest)
