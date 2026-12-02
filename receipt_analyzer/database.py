from __future__ import annotations

import hashlib
import os
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


CATEGORIES = [
    "Food",
    "Groceries",
    "Transport",
    "Shopping",
    "Healthcare",
    "Entertainment",
    "Bills",
    "Education",
    "Travel",
    "Other",
]

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("RECEIPT_DATA_DIR", ROOT_DIR / "data"))
DATABASE_PATH = Path(os.environ.get("RECEIPT_DB_PATH", DATA_DIR / "expenses.db"))
UPLOAD_DIR = Path(os.environ.get("RECEIPT_UPLOAD_DIR", DATA_DIR / "uploads"))


def _connect(db_path: str | Path = DATABASE_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(str(db_path), timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _resolve_image_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_file():
        return path
    relocated = UPLOAD_DIR / path.name
    return relocated if relocated.is_file() else path


@contextmanager
def connection(db_path: str | Path = DATABASE_PATH) -> Iterator[sqlite3.Connection]:
    conn = _connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_database(db_path: str | Path = DATABASE_PATH) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS expense_categories (
                name TEXT PRIMARY KEY
            );
            CREATE TABLE IF NOT EXISTS receipts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                merchant TEXT,
                receipt_date TEXT,
                subtotal REAL,
                total REAL,
                tax REAL,
                tax_percentage REAL,
                currency TEXT,
                category TEXT NOT NULL DEFAULT 'Other',
                confidence REAL,
                total_confidence REAL,
                image_sha256 TEXT,
                neural_category TEXT,
                neural_confidence REAL,
                image_path TEXT,
                filename TEXT,
                is_demo INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(category) REFERENCES expense_categories(name)
            );
            CREATE TABLE IF NOT EXISTS receipt_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                receipt_id INTEGER NOT NULL,
                description TEXT NOT NULL,
                amount REAL,
                FOREIGN KEY(receipt_id) REFERENCES receipts(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS ocr_text (
                receipt_id INTEGER PRIMARY KEY,
                text TEXT NOT NULL,
                extraction_text TEXT,
                average_confidence REAL,
                FOREIGN KEY(receipt_id) REFERENCES receipts(id) ON DELETE CASCADE
            );
            """
        )
        columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(receipts)").fetchall()
        }
        if "subtotal" not in columns:
            conn.execute("ALTER TABLE receipts ADD COLUMN subtotal REAL")
        if "tax_percentage" not in columns:
            conn.execute("ALTER TABLE receipts ADD COLUMN tax_percentage REAL")
        if "total_confidence" not in columns:
            conn.execute("ALTER TABLE receipts ADD COLUMN total_confidence REAL")
        if "image_sha256" not in columns:
            conn.execute("ALTER TABLE receipts ADD COLUMN image_sha256 TEXT")
        ocr_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(ocr_text)").fetchall()
        }
        if "extraction_text" not in ocr_columns:
            conn.execute("ALTER TABLE ocr_text ADD COLUMN extraction_text TEXT")
        conn.executemany(
            "INSERT OR IGNORE INTO expense_categories(name) VALUES (?)",
            [(category,) for category in CATEGORIES],
        )


def save_receipt(
    receipt: dict[str, Any],
    db_path: str | Path = DATABASE_PATH,
    upload_dir: str | Path = UPLOAD_DIR,
) -> int:
    """Persist a reviewed receipt and its OCR text/items in one transaction."""
    initialize_database(db_path)
    image_path: str | None = None
    image_bytes = receipt.get("image_bytes")
    image_sha256 = hashlib.sha256(image_bytes).hexdigest() if image_bytes else None
    if image_bytes:
        target_dir = Path(upload_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(receipt.get("filename") or "receipt.jpg").suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png"}:
            suffix = ".jpg"
        image_path = str(target_dir / f"{uuid.uuid4().hex}{suffix}")
        Path(image_path).write_bytes(image_bytes)

    try:
        with connection(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO receipts (
                    merchant, receipt_date, subtotal, total, tax, tax_percentage, currency, category,
                    confidence, total_confidence, image_sha256, neural_category, neural_confidence, image_path,
                    filename, is_demo
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt.get("merchant"),
                    receipt.get("receipt_date"),
                    receipt.get("subtotal"),
                    receipt.get("total"),
                    receipt.get("tax"),
                    receipt.get("tax_percentage"),
                    receipt.get("currency"),
                    receipt.get("category") or "Other",
                    receipt.get("confidence"),
                    receipt.get("total_confidence"),
                    image_sha256,
                    receipt.get("neural_category"),
                    receipt.get("neural_confidence"),
                    image_path,
                    receipt.get("filename"),
                    int(bool(receipt.get("is_demo", False))),
                ),
            )
            receipt_id = int(cursor.lastrowid)
            conn.execute(
                """
                INSERT INTO ocr_text(receipt_id, text, extraction_text, average_confidence)
                VALUES (?, ?, ?, ?)
                """,
                (
                    receipt_id,
                    receipt.get("ocr_text", ""),
                    receipt.get("extraction_text", receipt.get("ocr_text", "")),
                    receipt.get("ocr_confidence"),
                ),
            )
            conn.executemany(
                "INSERT INTO receipt_items(receipt_id, description, amount) VALUES (?, ?, ?)",
                [
                    (receipt_id, item["description"], item.get("amount"))
                    for item in receipt.get("items", [])
                    if item.get("description")
                ],
            )
            return receipt_id
    except Exception:
        if image_path and Path(image_path).exists():
            Path(image_path).unlink()
        raise


def get_receipts(db_path: str | Path = DATABASE_PATH) -> list[dict[str, Any]]:
    initialize_database(db_path)
    with connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT r.*, o.text AS ocr_text, o.extraction_text,
                   o.average_confidence AS ocr_confidence
            FROM receipts r
            LEFT JOIN ocr_text o ON o.receipt_id = r.id
            ORDER BY COALESCE(r.receipt_date, substr(r.created_at, 1, 10)) DESC, r.id DESC
            """
        ).fetchall()
        records = [dict(row) for row in rows]
        for record in records:
            resolved_path = _resolve_image_path(record.get("image_path"))
            if resolved_path:
                record["image_path"] = str(resolved_path)
        return records


def get_receipt_items(receipt_id: int, db_path: str | Path = DATABASE_PATH) -> list[dict[str, Any]]:
    with connection(db_path) as conn:
        return [
            dict(row)
            for row in conn.execute(
                "SELECT description, amount FROM receipt_items WHERE receipt_id = ? ORDER BY id",
                (receipt_id,),
            ).fetchall()
        ]


def find_duplicate_receipt(
    image_bytes: bytes, db_path: str | Path = DATABASE_PATH
) -> int | None:
    if not image_bytes:
        return None
    digest = hashlib.sha256(image_bytes).hexdigest()
    with connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, image_sha256, image_path FROM receipts WHERE image_path IS NOT NULL"
        ).fetchall()
    for row in rows:
        if row["image_sha256"] == digest:
            return int(row["id"])
        image_path = _resolve_image_path(row["image_path"])
        if image_path and image_path.is_file():
            if hashlib.sha256(image_path.read_bytes()).hexdigest() == digest:
                return int(row["id"])
    return None


def get_duplicate_groups(db_path: str | Path = DATABASE_PATH) -> list[list[int]]:
    with connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, image_sha256, image_path FROM receipts WHERE image_path IS NOT NULL"
        ).fetchall()
    grouped: dict[str, list[int]] = {}
    for row in rows:
        digest = row["image_sha256"]
        if not digest:
            image_path = _resolve_image_path(row["image_path"])
            if not image_path or not image_path.is_file():
                continue
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        grouped.setdefault(digest, []).append(int(row["id"]))
    return [sorted(ids) for ids in grouped.values() if len(ids) > 1]


def update_receipt(
    receipt_id: int,
    receipt: dict[str, Any],
    db_path: str | Path = DATABASE_PATH,
) -> None:
    with connection(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE receipts
            SET merchant = ?, receipt_date = ?, subtotal = ?, total = ?, tax = ?,
                tax_percentage = ?, currency = ?, category = ?, total_confidence = ?
            WHERE id = ?
            """,
            (
                receipt.get("merchant"),
                receipt.get("receipt_date"),
                receipt.get("subtotal"),
                receipt.get("total"),
                receipt.get("tax"),
                receipt.get("tax_percentage"),
                receipt.get("currency"),
                receipt.get("category") or "Other",
                receipt.get("total_confidence"),
                receipt_id,
            ),
        )
        if cursor.rowcount == 0:
            raise KeyError(f"Receipt {receipt_id} does not exist.")
        conn.execute(
            """
            INSERT INTO ocr_text(receipt_id, text, extraction_text, average_confidence)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(receipt_id) DO UPDATE SET
                text = excluded.text,
                extraction_text = excluded.extraction_text,
                average_confidence = excluded.average_confidence
            """,
            (
                receipt_id,
                receipt.get("ocr_text", ""),
                receipt.get("extraction_text", receipt.get("ocr_text", "")),
                receipt.get("ocr_confidence"),
            ),
        )
        conn.execute("DELETE FROM receipt_items WHERE receipt_id = ?", (receipt_id,))
        conn.executemany(
            "INSERT INTO receipt_items(receipt_id, description, amount) VALUES (?, ?, ?)",
            [
                (receipt_id, item["description"], item.get("amount"))
                for item in receipt.get("items", [])
                if item.get("description")
            ],
        )


def delete_receipt(receipt_id: int, db_path: str | Path = DATABASE_PATH) -> None:
    image_path: str | None = None
    with connection(db_path) as conn:
        row = conn.execute(
            "SELECT image_path FROM receipts WHERE id = ?", (receipt_id,)
        ).fetchone()
        if row:
            resolved_path = _resolve_image_path(row["image_path"])
            image_path = str(resolved_path) if resolved_path else None
            conn.execute("DELETE FROM receipts WHERE id = ?", (receipt_id,))
    if image_path:
        path = Path(image_path)
        if path.is_file():
            path.unlink()


def delete_demo_receipts(db_path: str | Path = DATABASE_PATH) -> int:
    with connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, image_path FROM receipts WHERE is_demo = 1"
        ).fetchall()
        conn.executemany(
            "DELETE FROM receipts WHERE id = ?", [(row["id"],) for row in rows]
        )
    for row in rows:
        image_path = _resolve_image_path(row["image_path"])
        if image_path and image_path.is_file():
            image_path.unlink()
    return len(rows)


def delete_all_receipts(db_path: str | Path = DATABASE_PATH) -> int:
    with connection(db_path) as conn:
        rows = conn.execute("SELECT id, image_path FROM receipts").fetchall()
        conn.execute("DELETE FROM receipts")
    for row in rows:
        image_path = _resolve_image_path(row["image_path"])
        if image_path and image_path.is_file():
            image_path.unlink()
    return len(rows)
