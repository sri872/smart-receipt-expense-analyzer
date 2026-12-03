from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from .database import (
    DATABASE_PATH,
    DATA_DIR,
    UPLOAD_DIR,
    backup_database,
    check_database_integrity,
    restore_database,
)


MODEL_DIR = DATA_DIR / "models"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
_MANIFEST_NAME = "manifest.json"
_FORMAT_VERSION = 1
_MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
_MAX_ARCHIVE_MEMBER_BYTES = 128 * 1024 * 1024
_MAX_ARCHIVE_TOTAL_BYTES = 256 * 1024 * 1024
_MAX_ARCHIVE_MEMBERS = 10_000
_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
_MAX_COMPRESSION_RATIO = 200


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _asset_files(directory: Path, prefix: str) -> dict[str, Path]:
    if not directory.exists():
        return {}
    return {
        f"{prefix}/{path.relative_to(directory).as_posix()}": path
        for path in sorted(directory.rglob("*"))
        if path.is_file() and not path.is_symlink()
    }


def _configuration_files() -> dict[str, Path]:
    allowlisted_paths = {
        "config/requirements.txt": PROJECT_ROOT / "requirements.txt",
        "config/run.sh": PROJECT_ROOT / "run.sh",
    }
    return {
        archive_name: path
        for archive_name, path in allowlisted_paths.items()
        if path.is_file() and not path.is_symlink()
    }


def create_full_backup(
    destination: str | Path,
    db_path: str | Path = DATABASE_PATH,
    upload_dir: str | Path = UPLOAD_DIR,
    model_dir: str | Path = MODEL_DIR,
) -> Path:
    """Create a verified archive of SQLite data, receipt images, and model files."""
    target = Path(destination)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing backup: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="receipt-full-backup-") as temporary:
        staged_database = Path(temporary) / "expenses.db"
        backup_database(staged_database, db_path)
        sources = {
            "expenses.db": staged_database,
            **_asset_files(Path(upload_dir), "uploads"),
            **_asset_files(Path(model_dir), "models"),
            **_configuration_files(),
        }
        if len(sources) + 1 > _MAX_ARCHIVE_MEMBERS:
            raise ValueError("The full backup contains too many files.")
        total_size = 0
        for archive_name, source in sources.items():
            size = source.stat().st_size
            if size > _MAX_ARCHIVE_MEMBER_BYTES:
                raise ValueError(f"Backup component exceeds the per-file size limit: {archive_name}")
            total_size += size
            if total_size > _MAX_ARCHIVE_TOTAL_BYTES:
                raise ValueError("The full backup exceeds the total uncompressed size limit.")
        manifest: dict[str, Any] = {
            "format_version": _FORMAT_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files": [],
        }
        created_target = False
        try:
            descriptor = os.open(target, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            created_target = True
            with os.fdopen(descriptor, "w+b") as destination:
                with zipfile.ZipFile(destination, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
                    for archive_name, source in sources.items():
                        data = source.read_bytes()
                        if len(data) > _MAX_ARCHIVE_MEMBER_BYTES:
                            raise ValueError(f"Backup component exceeds the per-file size limit: {archive_name}")
                        archive.writestr(archive_name, data)
                        manifest["files"].append({
                            "path": archive_name,
                            "size": len(data),
                            "sha256": _sha256(data),
                        })
                    archive.writestr(
                        _MANIFEST_NAME,
                        json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"),
                    )
        except Exception:
            if created_target:
                target.unlink(missing_ok=True)
            raise

    try:
        verify_full_backup(target)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    if os.name == "posix":
        target.chmod(0o600)
    return target


def _validated_archive(archive_path: str | Path) -> tuple[zipfile.ZipFile, dict[str, Any]]:
    if Path(archive_path).stat().st_size > _MAX_ARCHIVE_BYTES:
        raise ValueError("The full backup exceeds the compressed archive size limit.")
    archive = zipfile.ZipFile(archive_path, "r")
    try:
        infos = archive.infolist()
        if len(infos) > _MAX_ARCHIVE_MEMBERS:
            raise ValueError("The full backup contains too many files.")
        names = [info.filename for info in infos]
        if len(names) != len(set(names)) or _MANIFEST_NAME not in names:
            raise ValueError("The full backup has duplicate entries or no manifest.")
        info_by_name = {info.filename: info for info in infos}
        manifest_info = info_by_name[_MANIFEST_NAME]
        _validate_zip_member(manifest_info)
        if manifest_info.file_size > _MAX_MANIFEST_BYTES:
            raise ValueError("The full backup manifest exceeds the size limit.")
        manifest = json.loads(archive.read(_MANIFEST_NAME))
        if not isinstance(manifest, dict):
            raise ValueError("The full backup manifest is malformed.")
        if manifest.get("format_version") != _FORMAT_VERSION:
            raise ValueError("Unsupported full-backup format version.")
        files = manifest.get("files")
        if not isinstance(files, list):
            raise ValueError("The full backup manifest has no file list.")
        listed: dict[str, dict[str, Any]] = {}
        total_size = manifest_info.file_size
        for item in files:
            if not isinstance(item, dict):
                raise ValueError("The full backup manifest contains an invalid entry.")
            name = item.get("path")
            path = PurePosixPath(str(name))
            if (
                not isinstance(name, str)
                or not name
                or "\\" in name
                or path.is_absolute()
                or path.as_posix() != name
                or any(part in ("", ".") for part in path.parts)
                or ".." in path.parts
                or (
                    name != "expenses.db"
                    and (
                        not path.parts
                        or path.parts[0] not in {"uploads", "models", "config"}
                    )
                )
            ):
                raise ValueError("The full backup contains an unsafe file path.")
            if name in listed:
                raise ValueError("The full backup manifest contains duplicate paths.")
            size = item.get("size")
            if not isinstance(size, int) or size < 0 or size > _MAX_ARCHIVE_MEMBER_BYTES:
                raise ValueError("The full backup contains an invalid or oversized file.")
            total_size += size
            if total_size > _MAX_ARCHIVE_TOTAL_BYTES:
                raise ValueError("The full backup exceeds the total uncompressed size limit.")
            member_info = info_by_name.get(name)
            if member_info is None or member_info.file_size != size:
                raise ValueError(f"Backup size check failed for {name}.")
            _validate_zip_member(member_info)
            listed[name] = item
        if "expenses.db" not in listed or set(names) != set(listed) | {_MANIFEST_NAME}:
            raise ValueError("The full backup does not match its manifest.")
        for name, item in listed.items():
            contents = archive.read(name)
            if len(contents) != item.get("size") or _sha256(contents) != item.get("sha256"):
                raise ValueError(f"Backup integrity check failed for {name}.")
        with tempfile.TemporaryDirectory(prefix="receipt-full-backup-db-check-") as temporary:
            database_path = Path(temporary) / "expenses.db"
            database_path.write_bytes(archive.read("expenses.db"))
            with sqlite3.connect(str(database_path)) as database:
                integrity = database.execute("PRAGMA integrity_check").fetchone()[0]
                if integrity != "ok":
                    raise ValueError(f"Full backup database integrity check failed: {integrity}")
                if database.execute("PRAGMA foreign_key_check").fetchall():
                    raise ValueError("Full backup database contains foreign-key violations.")
        return archive, manifest
    except (KeyError, json.JSONDecodeError, TypeError, ValueError, zipfile.BadZipFile):
        archive.close()
        raise


def _validate_zip_member(info: zipfile.ZipInfo) -> None:
    """Reject unsafe ZIP members before reading or extracting their contents."""
    file_type = (info.external_attr >> 16) & 0o170000
    if file_type == stat.S_IFLNK:
        raise ValueError("The full backup contains a symbolic link.")
    if info.flag_bits & 0x1:
        raise ValueError("Password-protected ZIP members are not supported.")
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError("The full backup uses an unsupported compression method.")
    if info.file_size < 0 or info.file_size > _MAX_ARCHIVE_MEMBER_BYTES:
        raise ValueError("The full backup contains an invalid or oversized file.")
    if info.compress_size < 0 or info.compress_size > _MAX_ARCHIVE_BYTES:
        raise ValueError("The full backup contains invalid compressed data.")
    if info.file_size and (
        info.compress_size == 0
        or info.file_size / info.compress_size > _MAX_COMPRESSION_RATIO
    ):
        raise ValueError("The full backup compression ratio exceeds the safety limit.")


def verify_full_backup(archive_path: str | Path) -> dict[str, Any]:
    """Verify archive checksums and the SQLite database integrity."""
    archive, manifest = _validated_archive(archive_path)
    try:
        with tempfile.TemporaryDirectory(prefix="receipt-backup-verify-") as temporary:
            database = Path(temporary) / "expenses.db"
            database.write_bytes(archive.read("expenses.db"))
            integrity = check_database_integrity(database)
            if integrity != "ok":
                raise sqlite3.DatabaseError(
                    f"Full backup database failed integrity validation: {integrity}"
                )
        return {
            "created_at": manifest["created_at"],
            "file_count": len(manifest["files"]),
            "receipt_images": sum(
                item["path"].startswith("uploads/") for item in manifest["files"]
            ),
            "model_files": sum(
                item["path"].startswith("models/") for item in manifest["files"]
            ),
            "config_files": sum(
                item["path"].startswith("config/") for item in manifest["files"]
            ),
            "database_integrity": integrity,
        }
    finally:
        archive.close()


def _copy_without_overwrite(source: bytes, destination: Path) -> tuple[Path, bool]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    conflict = False
    if destination.exists():
        if destination.is_file() and _sha256(destination.read_bytes()) == _sha256(source):
            return destination, False
        conflict = True
        suffix = _sha256(source)[:12]
        candidate = destination.with_name(f"restored-{suffix}-{destination.name}")
        index = 1
        while candidate.exists():
            if candidate.is_file() and _sha256(candidate.read_bytes()) == _sha256(source):
                return candidate, True
            candidate = destination.with_name(
                f"restored-{suffix}-{index}-{destination.name}"
            )
            index += 1
        destination = candidate
    with destination.open("xb") as output:
        output.write(source)
    return destination, conflict


def restore_full_backup(
    archive_path: str | Path,
    db_path: str | Path = DATABASE_PATH,
    upload_dir: str | Path = UPLOAD_DIR,
    model_dir: str | Path = MODEL_DIR,
    backup_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Restore a verified database and add archived assets without overwriting files."""
    archive, manifest = _validated_archive(archive_path)
    root = Path(backup_dir) if backup_dir else Path(db_path).parent / "backups"
    restore_point = root / (
        f"before-full-restore-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.zip"
    )
    try:
        create_full_backup(restore_point, db_path, upload_dir, model_dir)
        with tempfile.TemporaryDirectory(prefix="receipt-full-restore-") as temporary:
            staged_db = Path(temporary) / "expenses.db"
            staged_db.write_bytes(archive.read("expenses.db"))
            image_paths: dict[str, str] = {}
            restored_images = restored_models = conflicts = 0
            for item in manifest["files"]:
                name = item["path"]
                if name == "expenses.db":
                    continue
                contents = archive.read(name)
                relative = PurePosixPath(name).parts[1:]
                if name.startswith("uploads/"):
                    root = Path(upload_dir).resolve()
                    destination = root.joinpath(*relative)
                    if not destination.resolve().is_relative_to(root):
                        raise ValueError("A restored image path escapes the upload directory.")
                    copied_to, conflict = _copy_without_overwrite(contents, destination)
                    image_paths[Path(name).name] = str(copied_to)
                    restored_images += 1
                    conflicts += int(conflict)
                elif name.startswith("models/"):
                    root = Path(model_dir).resolve()
                    destination = root.joinpath(*relative)
                    if not destination.resolve().is_relative_to(root):
                        raise ValueError("A restored model path escapes the model directory.")
                    _, conflict = _copy_without_overwrite(contents, destination)
                    restored_models += 1
                    conflicts += int(conflict)

            with sqlite3.connect(str(staged_db)) as database:
                for filename, destination in image_paths.items():
                    database.execute(
                        "UPDATE receipts SET image_path = ? "
                        "WHERE image_path IS NOT NULL AND "
                        "substr(image_path, -?) = ?",
                        (destination, len(filename), filename),
                    )
                database.commit()
            prior_database_backup = restore_database(
                staged_db,
                db_path,
                backup_dir=root,
            )
        return {
            "full_restore_point": str(restore_point),
            "database_backup": str(prior_database_backup),
            "restored_images": restored_images,
            "restored_models": restored_models,
            "configuration_files_archived": sum(
                item["path"].startswith("config/") for item in manifest["files"]
            ),
            "asset_conflicts_preserved": conflicts,
            "database_integrity": check_database_integrity(db_path),
        }
    finally:
        archive.close()
