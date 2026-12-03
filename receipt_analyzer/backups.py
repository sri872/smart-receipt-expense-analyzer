"""Verified local backup archives and staged, rollback-capable restore."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import stat
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from .database import DATABASE_PATH, DATA_DIR, UPLOAD_DIR
from .classifier import MODEL_PATH


MAX_BACKUP_ARCHIVE_BYTES = 256 * 1024 * 1024
MAX_BACKUP_MEMBER_BYTES = 128 * 1024 * 1024
MAX_BACKUP_TOTAL_BYTES = 256 * 1024 * 1024
MAX_BACKUP_MEMBERS = 10_000
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_COMPRESSION_RATIO = 200


def create_backup_bytes() -> bytes:
    files: dict[str, bytes] = {}
    total_size = 0

    def add_file(name: str, path: Path) -> None:
        nonlocal total_size
        if path.is_symlink():
            return
        size = path.stat().st_size
        if size > MAX_BACKUP_MEMBER_BYTES or total_size + size > MAX_BACKUP_TOTAL_BYTES:
            raise ValueError("Local data exceeds the backup size limits.")
        content = path.read_bytes()
        if len(content) != size:
            raise OSError(f"File changed while being backed up: {path.name}")
        files[name] = content
        total_size += size

    if Path(DATABASE_PATH).is_file():
        with tempfile.NamedTemporaryFile(suffix=".db") as snapshot:
            source = sqlite3.connect(str(DATABASE_PATH))
            target = sqlite3.connect(snapshot.name)
            try:
                source.backup(target)
            finally:
                target.close()
                source.close()
            snapshot.seek(0)
            database_copy = snapshot.read(MAX_BACKUP_MEMBER_BYTES + 1)
            if len(database_copy) > MAX_BACKUP_MEMBER_BYTES:
                raise ValueError("Database exceeds the backup size limit.")
            files["expenses.db"] = database_copy
            total_size += len(database_copy)
    for root_name, root in (("uploads", Path(UPLOAD_DIR)), ("models", MODEL_PATH.parent)):
        if root.exists():
            for path in root.rglob("*"):
                if path.is_file() and not path.is_symlink():
                    add_file(f"{root_name}/{path.relative_to(root).as_posix()}", path)
    manifest = {
        "format": "smart-receipt-backup",
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "components": {"uploads": Path(UPLOAD_DIR).exists(), "models": MODEL_PATH.parent.exists()},
        "files": {name: hashlib.sha256(content).hexdigest() for name, content in sorted(files.items())},
    }
    import io
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        for name, content in files.items():
            archive.writestr(name, content)
    result = output.getvalue()
    if len(result) > MAX_BACKUP_ARCHIVE_BYTES:
        raise ValueError("Compressed backup exceeds the archive size limit.")
    return result


def inspect_backup_bytes(blob: bytes) -> dict[str, Any]:
    import io
    try:
        if not isinstance(blob, bytes) or not blob or len(blob) > MAX_BACKUP_ARCHIVE_BYTES:
            raise ValueError("Backup is empty or exceeds the archive size limit.")
        archive = zipfile.ZipFile(io.BytesIO(blob))
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(infos) > MAX_BACKUP_MEMBERS or len(names) != len(set(names)) or "manifest.json" not in names:
            raise ValueError("Backup has duplicate entries or no manifest.")
        info_by_name = {info.filename: info for info in infos}
        manifest_info = info_by_name["manifest.json"]
        if manifest_info.file_size > MAX_MANIFEST_BYTES:
            raise ValueError("Backup manifest exceeds the size limit.")
        _validate_zip_info(manifest_info)
        manifest = json.loads(archive.read("manifest.json"))
        if not isinstance(manifest, dict) or manifest.get("format") != "smart-receipt-backup" or manifest.get("version") != 1:
            raise ValueError("Unsupported backup format.")
        components = manifest.get("components", {})
        if not isinstance(components, dict):
            raise ValueError("Invalid component metadata.")
        if any(key in components and not isinstance(components[key], bool) for key in ("uploads", "models")):
            raise ValueError("Invalid component metadata.")
        expected = manifest.get("files")
        if not isinstance(expected, dict) or set(names) != set(expected) | {"manifest.json"}:
            raise ValueError("Archive contents do not match its manifest.")
        content: dict[str, bytes] = {}
        total_uncompressed = manifest_info.file_size
        for name, digest in expected.items():
            item = PurePosixPath(name)
            info = info_by_name.get(name)
            if (
                not isinstance(name, str)
                or not name
                or "\\" in name
                or item.is_absolute()
                or item.as_posix() != name
                or any(part in ("", ".", "..") for part in item.parts)
                or not (name == "expenses.db" or name.startswith(("uploads/", "models/")))
                or info is None
            ):
                raise ValueError(f"Unsafe or unexpected archive path: {name}")
            _validate_zip_info(info)
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_BACKUP_TOTAL_BYTES:
                raise ValueError("Backup exceeds the total uncompressed size limit.")
            if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest.lower()):
                raise ValueError(f"Invalid checksum entry for {name}.")
            data = archive.read(name)
            if len(data) != info.file_size or hashlib.sha256(data).hexdigest() != digest.lower():
                raise ValueError(f"Checksum mismatch for {name}.")
            content[name] = data
        if "expenses.db" not in content:
            raise ValueError("Backup does not contain a database.")
        with tempfile.NamedTemporaryFile(suffix=".db") as temp:
            temp.write(content["expenses.db"])
            temp.flush()
            conn = sqlite3.connect(temp.name)
            try:
                integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
                if integrity != "ok":
                    raise ValueError(f"Backup database integrity check failed: {integrity}")
                foreign_key_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
                if foreign_key_errors:
                    raise ValueError("Backup database contains foreign-key violations.")
                counts = {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                          for table in ("receipts", "receipt_items", "user_corrections")
                          if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()}
            finally:
                conn.close()
        return {"manifest": manifest, "file_count": len(content), "image_count": sum(k.startswith("uploads/") for k in content), "model_count": sum(k.startswith("models/") for k in content), "database_counts": counts, "content": content}
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid backup archive: {exc}") from exc


def _validate_zip_info(info: zipfile.ZipInfo) -> None:
    if info.flag_bits & 0x1:
        raise ValueError("Password-protected ZIP members are not supported.")
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError("Backup uses an unsupported compression method.")
    file_type = (info.external_attr >> 16) & 0o170000
    if file_type == stat.S_IFLNK:
        raise ValueError("Backup contains a symbolic link.")
    if info.file_size < 0 or info.file_size > MAX_BACKUP_MEMBER_BYTES:
        raise ValueError("Backup contains an invalid or oversized file.")
    if info.compress_size < 0 or info.compress_size > MAX_BACKUP_ARCHIVE_BYTES:
        raise ValueError("Backup contains invalid compressed data.")
    if info.file_size and (info.compress_size == 0 or info.file_size / info.compress_size > MAX_COMPRESSION_RATIO):
        raise ValueError("Backup compression ratio exceeds the safety limit.")


def restore_backup_bytes(blob: bytes) -> dict[str, Any]:
    """Validate first, preserve current data, then swap staged components with rollback."""
    inspected = inspect_backup_bytes(blob)
    data_dir = Path(DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="receipt-restore-stage-", dir=data_dir.parent))
    safety = Path(tempfile.mkdtemp(prefix="receipt-restore-safety-", dir=data_dir.parent))
    components = [(Path(DATABASE_PATH), stage / "expenses.db", safety / "expenses.db")]
    upload_root, model_root = Path(UPLOAD_DIR), MODEL_PATH.parent
    components += [(upload_root, stage / "uploads", safety / "uploads"), (model_root, stage / "models", safety / "models")]
    component_state = inspected["manifest"].get("components", {"uploads": True, "models": True})
    try:
        for name, content in inspected["content"].items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            if os.name == "posix":
                target.chmod(0o600)
                target.parent.chmod(0o700)
        if component_state.get("uploads", True):
            (stage / "uploads").mkdir(exist_ok=True)
            if os.name == "posix":
                (stage / "uploads").chmod(0o700)
        if component_state.get("models", True):
            (stage / "models").mkdir(exist_ok=True)
            if os.name == "posix":
                (stage / "models").chmod(0o700)
        for live, staged, safe in components:
            if live.is_file() and staged.is_dir():
                continue
            remove_component = (live == upload_root and not component_state.get("uploads", True)) or (live == model_root and not component_state.get("models", True))
            if staged.exists() or remove_component:
                safe.parent.mkdir(parents=True, exist_ok=True)
                if live.exists():
                    shutil.copytree(live, safe) if live.is_dir() else shutil.copy2(live, safe)
                live.parent.mkdir(parents=True, exist_ok=True)
                old = live.with_name(live.name + ".restore-old")
                if old.exists():
                    raise FileExistsError(f"Restore staging path already exists: {old}")
                if live.exists():
                    os.replace(live, old)
                if staged.exists():
                    os.replace(staged, live)
        check = sqlite3.connect(str(Path(DATABASE_PATH)))
        try:
            integrity = check.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise ValueError(f"Restored database integrity check failed: {integrity}")
        finally:
            check.close()
        for live, _, _ in components:
            old = live.with_name(live.name + ".restore-old")
            if old.exists():
                shutil.rmtree(old) if old.is_dir() else old.unlink()
        return {k: v for k, v in inspected.items() if k != "content"} | {"safety_copy": str(safety)}
    except Exception:
        for live, staged, safe in reversed(components):
            old = live.with_name(live.name + ".restore-old")
            if old.exists():
                if live.exists():
                    shutil.rmtree(live) if live.is_dir() else live.unlink()
                os.replace(old, live)
        raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
