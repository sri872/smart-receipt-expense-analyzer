from __future__ import annotations

import hashlib
import math
import os
import re
import sqlite3
import tempfile
import uuid
from datetime import datetime
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


CATEGORIES = [
    "Groceries",
    "Clothing & Apparel",
    "Food & Dining",
    "Electronics",
    "Healthcare & Pharmacy",
    "Transportation",
    "Fuel",
    "Entertainment",
    "Shopping & Lifestyle",
    "Utilities & Bills",
    "Education",
    "Travel",
    "Personal Care",
    "Other",
]

LEGACY_CATEGORY_MAP = {
    "Food": "Food & Dining",
    "Transport": "Transportation",
    "Shopping": "Shopping & Lifestyle",
    "Healthcare": "Healthcare & Pharmacy",
    "Bills": "Utilities & Bills",
}
LEGACY_CATEGORIES = list(LEGACY_CATEGORY_MAP)
ALL_CATEGORIES = [*CATEGORIES, *LEGACY_CATEGORIES]


def category_equivalents(category: str | None) -> set[str]:
    value = str(category or "Other")
    equivalent = {value}
    mapped = LEGACY_CATEGORY_MAP.get(value)
    if mapped:
        equivalent.add(mapped)
    reverse = {legacy for legacy, current in LEGACY_CATEGORY_MAP.items() if current == value}
    equivalent.update(reverse)
    return equivalent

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
    database_file = Path(db_path)
    existed_before = database_file.exists()
    database_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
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
            CREATE TABLE IF NOT EXISTS user_corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                receipt_id INTEGER,
                original_text TEXT NOT NULL,
                predicted_category TEXT NOT NULL,
                corrected_category TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(receipt_id, original_text, corrected_category)
            );
            CREATE TABLE IF NOT EXISTS budgets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                month TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'All categories',
                currency TEXT NOT NULL,
                amount REAL NOT NULL CHECK(amount > 0),
                UNIQUE(month, category, currency)
            );
            CREATE TABLE IF NOT EXISTS exchange_rates (
                base_currency TEXT NOT NULL,
                quote_currency TEXT NOT NULL,
                rate REAL NOT NULL CHECK(rate > 0),
                rate_date TEXT NOT NULL,
                fetched_at TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'Frankfurter',
                PRIMARY KEY(base_currency, quote_currency)
            );
            CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS category_budgets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL, month TEXT NOT NULL, currency TEXT NOT NULL,
                amount REAL NOT NULL CHECK(amount > 0),
                UNIQUE(category, month, currency)
            );
            CREATE TABLE IF NOT EXISTS category_corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                receipt_id INTEGER, training_text TEXT NOT NULL, category TEXT NOT NULL,
                previous_category TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS app_auth (
                id INTEGER PRIMARY KEY CHECK(id = 1),
                username TEXT NOT NULL UNIQUE,
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                failed_attempts INTEGER NOT NULL DEFAULT 0,
                locked_until TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(receipts)").fetchall()
        }
        migrations = {
            "merchant": "TEXT", "receipt_date": "TEXT", "subtotal": "REAL",
            "total": "REAL", "tax": "REAL", "tax_percentage": "REAL",
            "currency": "TEXT", "category": "TEXT NOT NULL DEFAULT 'Other'",
            "confidence": "REAL", "total_confidence": "REAL", "image_sha256": "TEXT",
            "neural_category": "TEXT", "neural_confidence": "REAL", "image_path": "TEXT",
            "filename": "TEXT", "is_demo": "INTEGER NOT NULL DEFAULT 0",
            "created_at": "TEXT",
        }
        for column, definition in migrations.items():
            if column not in columns:
                conn.execute(f"ALTER TABLE receipts ADD COLUMN {column} {definition}")
        conn.execute("UPDATE receipts SET created_at=CURRENT_TIMESTAMP WHERE created_at IS NULL")
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(receipts)")}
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
        rate_columns = {row["name"] for row in conn.execute("PRAGMA table_info(exchange_rates)")}
        if "source" not in rate_columns:
            conn.execute("ALTER TABLE exchange_rates ADD COLUMN source TEXT NOT NULL DEFAULT 'Frankfurter'")
        conn.execute("INSERT OR IGNORE INTO app_settings(key, value) VALUES ('base_currency', 'INR')")
        conn.executemany(
            "INSERT OR IGNORE INTO expense_categories(name) VALUES (?)",
            [(category,) for category in ALL_CATEGORIES],
        )
        _migrate_legacy_categories(conn)
        _migrate_legacy_feedback_and_budgets(conn)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_receipts_date_id ON receipts(receipt_date DESC, id DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_receipts_merchant ON receipts(merchant)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_receipts_currency_category ON receipts(currency, category)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_receipt_items_receipt_id ON receipt_items(receipt_id)")
    if not existed_before and os.name == "posix" and database_file.exists():
        database_file.chmod(0o600)


def _migrate_legacy_categories(conn: sqlite3.Connection) -> None:
    """Map legacy category values to new taxonomy."""
    # First, update receipts to use new category names
    for legacy, new in LEGACY_CATEGORY_MAP.items():
        conn.execute(
            "UPDATE receipts SET category = ? WHERE category = ?",
            (new, legacy),
        )
    # Then update the category table - only if legacy exists and new doesn't
    for legacy, new in LEGACY_CATEGORY_MAP.items():
        # Check if legacy exists
        legacy_exists = conn.execute(
            "SELECT 1 FROM expense_categories WHERE name = ?", (legacy,)
        ).fetchone()
        # Check if new already exists
        new_exists = conn.execute(
            "SELECT 1 FROM expense_categories WHERE name = ?", (new,)
        ).fetchone()
        if legacy_exists and not new_exists:
            conn.execute(
                "UPDATE expense_categories SET name = ? WHERE name = ?",
                (new, legacy),
            )
        # Keep legacy names as aliases so older checkouts and APIs can still
        # write their historical category labels after the taxonomy migration.


def _migrate_legacy_feedback_and_budgets(conn: sqlite3.Connection) -> None:
    """Copy older checkout feedback/budgets into the active tables idempotently."""
    tables = {
        row["name"]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if "category_corrections" in tables:
        columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(category_corrections)")
        }
        required = {"receipt_id", "training_text", "category"}
        if required.issubset(columns):
            previous = "previous_category" if "previous_category" in columns else "NULL"
            created = "created_at" if "created_at" in columns else "CURRENT_TIMESTAMP"
            for row in conn.execute(
                f"""SELECT receipt_id, training_text, category, {previous} AS previous_category,
                           {created} AS created_at FROM category_corrections"""
            ).fetchall():
                text = str(row["training_text"] or "").strip()
                corrected = LEGACY_CATEGORY_MAP.get(row["category"], row["category"])
                predicted = LEGACY_CATEGORY_MAP.get(row["previous_category"], row["previous_category"])
                if not predicted and row["receipt_id"] is not None:
                    receipt = conn.execute(
                        "SELECT category FROM receipts WHERE id=?", (row["receipt_id"],)
                    ).fetchone()
                    predicted = receipt["category"] if receipt else None
                if text and corrected in CATEGORIES:
                    conn.execute(
                        """INSERT OR IGNORE INTO user_corrections
                           (receipt_id, original_text, predicted_category, corrected_category, created_at)
                           VALUES (?, ?, ?, ?, ?)""",
                        (row["receipt_id"], text, predicted if predicted in CATEGORIES else "Other",
                         corrected, row["created_at"] or datetime.now().isoformat()),
                    )

    if "category_budgets" in tables:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(category_budgets)")}
        if {"category", "month", "currency", "amount"}.issubset(columns):
            for row in conn.execute(
                "SELECT month, category, currency, amount FROM category_budgets"
            ).fetchall():
                category = LEGACY_CATEGORY_MAP.get(row["category"], row["category"])
                if category in CATEGORIES or category == "All categories":
                    conn.execute(
                        """INSERT OR IGNORE INTO budgets(month, category, currency, amount)
                           VALUES (?, ?, ?, ?)""",
                        (row["month"], category, row["currency"], row["amount"]),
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
        target_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        suffix = Path(receipt.get("filename") or "receipt.jpg").suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".pdf"}:
            suffix = ".jpg"
        image_path = str(target_dir / f"{uuid.uuid4().hex}{suffix}")
        descriptor = os.open(image_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as stored_image:
            stored_image.write(image_bytes)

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
            WHERE COALESCE(r.filename, '') NOT LIKE 'correction_%'
            ORDER BY COALESCE(r.receipt_date, substr(r.created_at, 1, 10)) DESC, r.id DESC
            """
        ).fetchall()
        records = [dict(row) for row in rows]
        for record in records:
            resolved_path = _resolve_image_path(record.get("image_path"))
            if resolved_path:
                record["image_path"] = str(resolved_path)
        return records


def save_user_correction(
    receipt_id: int,
    original_text: str,
    predicted_category: str,
    corrected_category: str,
    db_path: str | Path = DATABASE_PATH,
) -> None:
    """Persist reviewed labels independently from financial receipt records."""
    initialize_database(db_path)
    with connection(db_path) as conn:
        conn.execute(
            """INSERT OR IGNORE INTO user_corrections
               (receipt_id, original_text, predicted_category, corrected_category)
               VALUES (?, ?, ?, ?)""",
            (receipt_id, original_text, predicted_category, corrected_category),
        )


def get_user_corrections(db_path: str | Path = DATABASE_PATH) -> list[dict[str, Any]]:
    initialize_database(db_path)
    with connection(db_path) as conn:
        rows = conn.execute(
            """SELECT original_text AS training_text, corrected_category AS category
               FROM user_corrections
               UNION ALL
               SELECT o.text AS training_text, r.category
               FROM receipts r JOIN ocr_text o ON o.receipt_id = r.id
               WHERE r.filename LIKE 'correction_%'"""
        ).fetchall()
        return [dict(row) for row in rows]


def save_budget(month: str, category: str, currency: str, amount: float, budget_id: int | None = None, db_path: str | Path = DATABASE_PATH) -> int:
    initialize_database(db_path)
    try:
        datetime.strptime(month, "%Y-%m")
    except (ValueError, TypeError):
        raise ValueError("Budget month must use YYYY-MM and amount must be positive.") from None
    if not math.isfinite(float(amount)) or float(amount) <= 0 or category not in {*CATEGORIES, "All categories"} or not currency:
        raise ValueError("Budget month must use YYYY-MM and amount must be positive.")
    with connection(db_path) as conn:
        if budget_id is not None:
            cur = conn.execute("UPDATE budgets SET month=?, category=?, currency=?, amount=? WHERE id=?", (month, category or "All categories", currency, float(amount), budget_id))
            if not cur.rowcount:
                raise KeyError(f"Budget {budget_id} does not exist.")
            return budget_id
        cur = conn.execute("""INSERT INTO budgets(month, category, currency, amount) VALUES(?,?,?,?)
            ON CONFLICT(month, category, currency) DO UPDATE SET amount=excluded.amount RETURNING id""", (month, category or "All categories", currency, float(amount)))
        return int(cur.fetchone()[0])


def get_budgets(db_path: str | Path = DATABASE_PATH) -> list[dict[str, Any]]:
    initialize_database(db_path)
    with connection(db_path) as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM budgets ORDER BY month DESC, currency, category")]


def delete_budget(budget_id: int, db_path: str | Path = DATABASE_PATH) -> None:
    with connection(db_path) as conn:
        cur = conn.execute("DELETE FROM budgets WHERE id=?", (budget_id,))
        if not cur.rowcount:
            raise KeyError(f"Budget {budget_id} does not exist.")


def get_receipt_items(receipt_id: int, db_path: str | Path = DATABASE_PATH) -> list[dict[str, Any]]:
    with connection(db_path) as conn:
        return [
            dict(row)
            for row in conn.execute(
                "SELECT description, amount FROM receipt_items WHERE receipt_id = ? ORDER BY id",
                (receipt_id,),
            ).fetchall()
        ]


def find_duplicate_receipt(image_bytes: bytes | str, *args: Any,
                           db_path: str | Path = DATABASE_PATH) -> int | None:
    """Find an exact file duplicate, with the previous date/total/hash API retained."""
    date_value = None
    total_value = None
    expected_hash = None
    if isinstance(image_bytes, str) and len(args) >= 2:
        date_value, total_value, expected_hash = image_bytes, args[0], args[1]
        if len(args) >= 3:
            db_path = args[2]
    elif args:
        db_path = args[0]
    if expected_hash:
        with connection(db_path) as conn:
            row = conn.execute("""SELECT id FROM receipts WHERE receipt_date=? AND total=?
                AND image_sha256=? ORDER BY id LIMIT 1""",
                (date_value, total_value, expected_hash)).fetchone()
        return int(row["id"]) if row else None
    if not image_bytes or not isinstance(image_bytes, bytes):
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


# Compatibility APIs retained for the Projects checkout's analytics, currency,
# and recovery modules. The active Streamlit app uses the newer APIs above.
def get_setting(key: str, default: str | None = None, db_path: str | Path = DATABASE_PATH) -> str | None:
    initialize_database(db_path)
    with connection(db_path) as conn:
        row = conn.execute("SELECT value FROM app_settings WHERE key=?", (key,)).fetchone()
    return str(row["value"]) if row else default


def set_setting(key: str, value: str, db_path: str | Path = DATABASE_PATH) -> None:
    if not key.strip():
        raise ValueError("A setting key is required.")
    initialize_database(db_path)
    with connection(db_path) as conn:
        conn.execute("""INSERT INTO app_settings(key,value) VALUES(?,?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value""", (key, value))


def set_category_budget(category: str, month: str, currency: str, amount: Any,
                        db_path: str | Path = DATABASE_PATH) -> None:
    from decimal import Decimal, InvalidOperation
    if category not in ALL_CATEGORIES:
        raise ValueError(f"Unknown expense category: {category}")
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month):
        raise ValueError("Budget month must use YYYY-MM format.")
    if not re.fullmatch(r"[A-Z]{3}", currency):
        raise ValueError("Currency must be a three-letter uppercase code.")
    try:
        value = Decimal(str(amount))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError("Budget amount must be a valid number.") from exc
    if not value.is_finite() or value <= 0:
        raise ValueError("Budget amount must be greater than zero.")
    initialize_database(db_path)
    with connection(db_path) as conn:
        conn.execute("""INSERT INTO category_budgets(category,month,currency,amount)
            VALUES(?,?,?,?) ON CONFLICT(category,month,currency)
            DO UPDATE SET amount=excluded.amount""", (category, month, currency, float(value)))


def get_category_budgets(month: str | None = None,
                         db_path: str | Path = DATABASE_PATH) -> list[dict[str, Any]]:
    initialize_database(db_path)
    query = "SELECT id,category,month,currency,amount FROM category_budgets"
    params: tuple[Any, ...] = ()
    if month:
        query += " WHERE month=?"
        params = (month,)
    query += " ORDER BY month DESC,currency,category"
    with connection(db_path) as conn:
        return [dict(row) for row in conn.execute(query, params)]


def delete_category_budget(budget_id: int, db_path: str | Path = DATABASE_PATH) -> None:
    with connection(db_path) as conn:
        conn.execute("DELETE FROM category_budgets WHERE id=?", (budget_id,))


def record_category_correction(receipt_id: int | None, training_text: str, category: str,
                               previous_category: str | None = None,
                               db_path: str | Path = DATABASE_PATH) -> int:
    text = str(training_text or "").strip()
    normalized = LEGACY_CATEGORY_MAP.get(category, category)
    predicted = LEGACY_CATEGORY_MAP.get(previous_category, previous_category)
    if not text or normalized not in CATEGORIES:
        raise ValueError("A correction requires text and a supported category.")
    initialize_database(db_path)
    with connection(db_path) as conn:
        existing = conn.execute("""SELECT id FROM category_corrections
            WHERE COALESCE(receipt_id,-1)=COALESCE(?,-1) AND training_text=? AND category=?""",
            (receipt_id, text, category)).fetchone()
        if existing:
            correction_id = int(existing["id"])
        else:
            cursor = conn.execute("""INSERT INTO category_corrections
                (receipt_id,training_text,category,previous_category,created_at)
                VALUES(?,?,?,?,?)""", (receipt_id,text,category,previous_category,datetime.now().isoformat(timespec="seconds")))
            correction_id = int(cursor.lastrowid)
        conn.execute("""INSERT OR IGNORE INTO user_corrections
            (receipt_id,original_text,predicted_category,corrected_category)
            VALUES(?,?,?,?)""", (receipt_id,text,predicted if predicted in CATEGORIES else "Other",normalized))
        return correction_id


def get_category_corrections(db_path: str | Path = DATABASE_PATH) -> list[dict[str, Any]]:
    initialize_database(db_path)
    with connection(db_path) as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM category_corrections ORDER BY created_at,id")]


def delete_category_correction(correction_id: int, db_path: str | Path = DATABASE_PATH) -> None:
    with connection(db_path) as conn:
        conn.execute("DELETE FROM category_corrections WHERE id=?", (correction_id,))


def get_cached_exchange_rates(base_currency: str,
                              db_path: str | Path = DATABASE_PATH) -> dict[str, Any] | None:
    initialize_database(db_path)
    with connection(db_path) as conn:
        rows = conn.execute("""SELECT * FROM exchange_rates WHERE base_currency=?
            ORDER BY fetched_at DESC,rate_date DESC""", (base_currency.upper(),)).fetchall()
    if not rows:
        return None
    newest = rows[0]
    return {"base_currency": base_currency.upper(), "rate_date": newest["rate_date"],
            "fetched_at": newest["fetched_at"], "source": newest["source"],
            "rates": {row["quote_currency"]: row["rate"] for row in rows}}


def store_exchange_rates(base_currency: str, rates: dict[str, Any], rate_date: str,
                         fetched_at: str, source: str,
                         db_path: str | Path = DATABASE_PATH) -> None:
    initialize_database(db_path)
    with connection(db_path) as conn:
        conn.execute("DELETE FROM exchange_rates WHERE base_currency=?", (base_currency.upper(),))
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(exchange_rates)")}
        for quote, rate in rates.items():
            if quote.upper() == base_currency.upper():
                continue
            if "source" in columns:
                conn.execute("""INSERT INTO exchange_rates
                    (base_currency,quote_currency,rate,rate_date,fetched_at,source)
                    VALUES(?,?,?,?,?,?)""", (base_currency.upper(),quote.upper(),float(rate),rate_date,fetched_at,source))
            else:
                conn.execute("""INSERT INTO exchange_rates
                    (base_currency,quote_currency,rate,rate_date,fetched_at)
                    VALUES(?,?,?,?,?)""", (base_currency.upper(),quote.upper(),float(rate),rate_date,fetched_at))


def check_database_integrity(db_path: str | Path = DATABASE_PATH) -> str:
    with sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True) as conn:
        row = conn.execute("PRAGMA integrity_check").fetchone()
    return str(row[0])


def backup_database(destination: str | Path, db_path: str | Path = DATABASE_PATH) -> Path:
    target, source = Path(destination), Path(db_path)
    if target.resolve() == source.resolve():
        raise ValueError("Backup destination must differ from the live database.")
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing backup: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(target, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.close(descriptor)
    try:
        with sqlite3.connect(str(source)) as live, sqlite3.connect(str(target)) as backup:
            live.backup(backup)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    if check_database_integrity(target) != "ok":
        target.unlink(missing_ok=True)
        raise sqlite3.DatabaseError("Database backup failed its integrity check.")
    if os.name == "posix":
        target.chmod(0o600)
    return target


def restore_database(backup_path: str | Path, db_path: str | Path = DATABASE_PATH,
                     backup_dir: str | Path | None = None) -> Path | None:
    source, target = Path(backup_path), Path(db_path)
    if check_database_integrity(source) != "ok":
        raise sqlite3.DatabaseError("Restore source failed its integrity check.")
    saved_target = None
    if target.exists():
        directory = Path(backup_dir) if backup_dir else target.parent / "backups"
        saved_target = directory / f"{target.stem}-before-restore-{datetime.now().strftime('%Y%m%d%H%M%S')}.sqlite"
        backup_database(saved_target, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".restore-", suffix=".sqlite", dir=target.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with sqlite3.connect(str(source)) as source_conn, sqlite3.connect(str(temporary)) as temp_conn:
            source_conn.backup(temp_conn)
        if check_database_integrity(temporary) != "ok":
            raise sqlite3.DatabaseError("Staged restore failed its integrity check.")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return saved_target
