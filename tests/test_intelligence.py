from datetime import date, timedelta
from datetime import datetime, timezone
import stat

import cv2
import numpy as np
from receipt_analyzer.anomaly import detect_expense_anomalies
from receipt_analyzer.auth import authenticate, create_account, session_is_expired
from receipt_analyzer.database import initialize_database, save_receipt
from receipt_analyzer.integrity import analyze_receipt_integrity, find_perceptual_duplicates
from receipt_analyzer.product_prices import compare_product_prices, normalize_product
from receipt_analyzer.normalization import extract_keywords, normalize_merchant_name, normalize_receipt_date
from receipt_analyzer.processing import configured_ocr_languages
from receipt_analyzer.rag import retrieve_receipts


def test_legacy_checkout_feedback_and_budgets_migrate_idempotently(tmp_path):
    from receipt_analyzer.database import connection, get_budgets, get_user_corrections

    db = tmp_path / "legacy-checkout.sqlite"
    initialize_database(db)
    receipt_id = save_receipt(
        {"merchant": "Local cafe", "receipt_date": "2026-01-03", "total": 12,
         "currency": "USD", "category": "Food & Dining", "ocr_text": "sample receipt", "items": []},
        db_path=db,
        upload_dir=tmp_path / "uploads",
    )
    with connection(db) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS category_corrections (
            id INTEGER PRIMARY KEY, receipt_id INTEGER, training_text TEXT NOT NULL,
            category TEXT NOT NULL, previous_category TEXT, created_at TEXT)""")
        conn.execute("""INSERT INTO category_corrections
            (receipt_id, training_text, category, previous_category, created_at)
            VALUES (?, 'receipt item words', 'Food', 'Shopping', '2026-01-04T10:00:00')""", (receipt_id,))
        conn.execute("""CREATE TABLE IF NOT EXISTS category_budgets (
            id INTEGER PRIMARY KEY, category TEXT NOT NULL, month TEXT NOT NULL,
            currency TEXT NOT NULL, amount REAL NOT NULL)""")
        conn.execute("INSERT INTO category_budgets(category,month,currency,amount) VALUES ('Food','2026-01','USD',75)")

    initialize_database(db)
    initialize_database(db)
    corrections = get_user_corrections(db)
    budgets = get_budgets(db)
    assert len(corrections) == 1
    assert corrections[0]["training_text"] == "receipt item words"
    assert corrections[0]["category"] == "Food & Dining"
    assert len(budgets) == 1
    assert {key: budgets[0][key] for key in ("month", "category", "currency", "amount")} == {
        "month": "2026-01", "category": "Food & Dining", "currency": "USD", "amount": 75.0
    }


def test_anomaly_detection_is_currency_separated_and_requires_history():
    too_few = [{"receipt_date": "2026-01-01", "total": 25, "currency": "USD"}]
    assert detect_expense_anomalies(too_few)["insufficient_currencies"] == ["USD"]

    rows = []
    for index in range(31):
        rows.append({
            "id": index + 1,
            "merchant": "Corner Cafe" if index < 30 else "Unknown Store",
            "receipt_date": (date(2026, 1, 1) + timedelta(days=index)).isoformat(),
            "category": "Food & Dining",
            "currency": "USD" if index < 30 else "EUR",
            "total": 700 if index == 29 else 15 + index % 4 if index < 30 else 700,
        })
    result = detect_expense_anomalies(rows, min_history=20)
    assert result["currencies_analyzed"] == ["USD"]
    assert result["insufficient_currencies"] == ["EUR"]
    assert "do not establish fraud" in result["interpretation"]
    assert all(row["currency"] == "USD" and row["label"] == "Suspicious indicator" for row in result["findings"])
    assert any("amount is high" in row["reason"].lower() for row in result["findings"])


def test_product_matching_requires_equal_explicit_package_size_and_currency():
    assert normalize_product("Organic Oat Milk 1 L") == normalize_product("Organic Oat Milk 1000 ml")
    assert normalize_product("Organic Oat Milk 500 ml") != normalize_product("Organic Oat Milk 1 L")
    assert normalize_product("Organic Oat Milk") is None
    assert normalize_product("Juice 1 fl oz") == normalize_product("Juice 29.5735 ml")
    assert normalize_product("Almonds 1 oz") != normalize_product("Almonds 1 fl oz")

    rows = [
        {"id": 1, "receipt_date": "2026-01-01", "merchant": "Shop A", "currency": "USD",
         "items": [{"description": "Organic Oat Milk 1 L", "amount": 3.00}, {"description": "Bananas", "amount": 2.00}]},
        {"id": 2, "receipt_date": "2026-02-01", "merchant": "Shop B", "currency": "USD",
         "items": [{"description": "Organic Oat Milk 1000 ml", "amount": 3.50}]},
        {"id": 3, "receipt_date": "2026-02-02", "merchant": "Shop C", "currency": "USD",
         "items": [{"description": "Organic Oat Milk 500 ml", "amount": 2.00}]},
        {"id": 4, "receipt_date": "2026-02-03", "merchant": "Shop D", "currency": "EUR",
         "items": [{"description": "Organic Oat Milk 1 L", "amount": 4.00}]},
    ]
    result = compare_product_prices(rows)
    assert len(result["comparisons"]) == 1
    comparison = result["comparisons"][0]
    assert comparison["package_size"] == "1000 volume_ml"
    assert comparison["merchants"] == ["Shop A", "Shop B"]
    assert comparison["change"] == 0.5
    assert result["skipped_unmatched_or_unpriced_items"] == 1


def test_product_price_alert_uses_same_merchant_and_matching_size_history():
    rows = [
        {"id": index, "receipt_date": f"2026-0{index}-01", "merchant": "Market", "currency": "USD",
         "items": [{"description": "Rice 1 kg", "amount": price}]}
        for index, price in ((1, 5), (2, 5.1), (3, 4.9), (4, 8))
    ]
    comparison = compare_product_prices(rows)["comparisons"][0]
    assert comparison["merchant_price_alerts"][0]["deviation_percent"] >= 50


def test_receipt_integrity_returns_review_indicators_without_rejecting_records():
    receipt = {"id": 1, "merchant": "Corner Cafe", "receipt_date": "2026-01-01", "currency": "USD",
               "subtotal": 10, "tax": 1, "total": 13, "image_sha256": "abc"}
    duplicate = {"id": 2, "merchant": "Different", "image_sha256": "abc"}
    result = analyze_receipt_integrity(receipt, [duplicate], [{"amount": 9}, {"amount": 1}])
    assert result["status"] == "Needs review"
    assert {item["label"] for item in result["indicators"]} == {"Potential duplicate", "Needs review"}
    assert "cannot prove" in result["disclaimer"]


def test_receipt_integrity_marks_missing_evidence_as_insufficient():
    result = analyze_receipt_integrity({"id": 1}, [])
    assert result["status"] == "Insufficient information"
    assert result["indicators"] == []
    assert analyze_receipt_integrity({"id": 2, "total": 10}, [])["status"] == "Insufficient information"


def test_perceptual_duplicate_review_is_non_destructive(tmp_path):
    base = np.full((180, 120, 3), 255, dtype=np.uint8)
    cv2.rectangle(base, (20, 20), (100, 160), (0, 0, 0), 3)
    cv2.putText(base, "TOTAL 12", (28, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    resized = cv2.resize(base, (116, 174))
    changed = np.full_like(base, 255)
    changed[3:177, 2:118] = resized
    unrelated = np.zeros_like(base)
    cv2.circle(unrelated, (60, 90), 45, (255, 255, 255), -1)
    _, first = cv2.imencode(".png", base)
    _, second = cv2.imencode(".png", changed)
    _, third = cv2.imencode(".png", unrelated)
    (tmp_path / "first.png").write_bytes(first.tobytes())
    (tmp_path / "second.png").write_bytes(second.tobytes())
    (tmp_path / "unrelated.png").write_bytes(third.tobytes())
    receipt = {"id": 1, "image_path": str(tmp_path / "first.png"), "image_sha256": "first-hash"}
    rows = [
        receipt,
        {"id": 2, "image_path": str(tmp_path / "second.png"), "image_sha256": "different-hash"},
        {"id": 3, "image_path": str(tmp_path / "unrelated.png"), "image_sha256": "unrelated-hash"},
    ]
    matches = find_perceptual_duplicates(receipt, rows, max_distance=6, upload_dir=tmp_path)
    assert [item["receipt_id"] for item in matches] == [2]
    assert matches[0]["label"] == "Potential duplicate"
    assert "does not establish" in matches[0]["reason"]


def test_nlp_normalization_preserves_unicode_keywords_dates_and_configurable_ocr(monkeypatch):
    assert normalize_merchant_name("Café Étoile, LLC") == "café étoile"
    assert extract_keywords("Café con leche 250 ml and apples")[:2] == ["café", "con"]
    assert normalize_receipt_date("24 November 2026") == "2026-11-24"
    assert normalize_receipt_date("not a date") is None
    monkeypatch.setenv("RECEIPT_OCR_LANGUAGES", "en,es,fr,en")
    assert configured_ocr_languages() == ("en", "es", "fr")
    monkeypatch.setenv("RECEIPT_OCR_LANGUAGES", "english!")
    import pytest
    with pytest.raises(ValueError, match="EasyOCR language codes"):
        configured_ocr_languages()


def test_retrieval_includes_structured_item_descriptions():
    rows = [
        {"id": 1, "merchant": "North Market LLC", "ocr_text": "Total 4.50",
         "items": [{"description": "Organic Oat Milk 1 L"}]},
        {"id": 2, "merchant": "Book Shop", "ocr_text": "Total 12.00",
         "items": [{"description": "Notebook"}]},
    ]
    matches = retrieve_receipts("organic oat milk", rows)
    assert matches and matches[0]["id"] == 1


def test_launcher_binds_to_loopback_by_default():
    source = (__import__("pathlib").Path(__file__).resolve().parents[1] / "run.sh").read_text()
    assert '--server.address "${STREAMLIT_ADDRESS:-127.0.0.1}"' in source


def test_local_auth_hashes_password_throttles_failures_and_recovers(tmp_path):
    db = tmp_path / "auth.db"
    now = datetime(2026, 12, 3, tzinfo=timezone.utc)
    assert authenticate("owner", "anything", db, now=now)["reason"] == "setup_required"
    create_account("owner", "correct horse battery staple", "correct horse battery staple", db)
    import sqlite3
    with sqlite3.connect(db) as conn:
        salt, password_hash = conn.execute("SELECT salt,password_hash FROM app_auth").fetchone()
    assert len(salt) >= 16 and len(password_hash) == 64
    assert b"correct horse" not in password_hash
    for _ in range(4):
        assert authenticate("owner", "wrong password", db, now=now)["reason"] == "invalid"
    locked = authenticate("owner", "wrong password", db, now=now)
    assert locked["reason"] == "locked"
    assert authenticate("owner", "correct horse battery staple", db, now=now)["reason"] == "locked"
    unlocked = authenticate("owner", "correct horse battery staple", db, now=now + timedelta(minutes=16))
    assert unlocked["ok"]


def test_session_expiry_and_owner_only_permissions_for_new_local_data(tmp_path):
    now = datetime(2026, 12, 3, tzinfo=timezone.utc)
    assert not session_is_expired(now, now=now + timedelta(minutes=29))
    assert session_is_expired(now, now=now + timedelta(minutes=30))
    db, uploads = tmp_path / "private" / "expenses.db", tmp_path / "private" / "uploads"
    initialize_database(db)
    save_receipt({"filename": "private.png", "image_bytes": b"local image"}, db, uploads)
    assert stat.S_IMODE(db.stat().st_mode) & 0o077 == 0
    assert stat.S_IMODE((uploads / next(p.name for p in uploads.iterdir())).stat().st_mode) & 0o077 == 0


def test_auth_schema_migration_is_repeatable_and_preserves_receipts(tmp_path):
    import sqlite3
    db = tmp_path / "migration.db"
    initialize_database(db)
    save_receipt({"merchant": "Keep Me", "receipt_date": "2026-01-01", "total": 20,
                  "category": "Groceries", "ocr_text": "milk bread", "items": []}, db)
    initialize_database(db)
    initialize_database(db)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT merchant,total FROM receipts").fetchall() == [("Keep Me", 20.0)]
        assert conn.execute("SELECT COUNT(*) FROM app_auth").fetchone()[0] == 0
        assert {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")} >= {
            "idx_receipts_date_id", "idx_receipts_merchant", "idx_receipt_items_receipt_id"
        }
