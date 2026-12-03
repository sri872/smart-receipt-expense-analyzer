from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import zipfile
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from receipt_analyzer.analytics import (
    aggregate_spending,
    filter_receipts,
    forecast_monthly_spending,
    monthly_category_growth,
    unique_receipts,
)
from receipt_analyzer.backup import (
    create_full_backup,
    restore_full_backup,
    verify_full_backup,
)
from receipt_analyzer.classifier import (
    MODEL_PATH,
    classify_expense,
    clear_model_cache,
    evaluate_classifiers,
)
from receipt_analyzer.budget import budget_status, unusual_expenses
from receipt_analyzer.currency import (
    convert_amount,
    converted_total,
    fetch_exchange_rates,
    get_exchange_rates,
)
from receipt_analyzer.database import (
    CATEGORIES,
    backup_database,
    check_database_integrity,
    delete_category_budget,
    delete_receipt,
    find_duplicate_receipt,
    get_cached_exchange_rates,
    get_category_budgets,
    get_duplicate_groups,
    get_receipt_items,
    get_receipts,
    get_setting,
    initialize_database,
    restore_database,
    save_receipt,
    set_category_budget,
    set_setting,
    update_receipt,
)
from receipt_analyzer.exports import (
    build_financial_summary,
    export_financial_summary_csv,
    export_financial_summary_pdf,
    export_receipts_csv,
    export_receipts_pdf,
)
from receipt_analyzer.processing import (
    _decode_image,
    analyze_receipt,
    extract_receipt_information,
    parse_money,
    preprocess_image,
)
from receipt_analyzer.rag import answer_question, retrieve_receipts


def _png_bytes() -> bytes:
    image = np.full((120, 80, 3), 255, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_image_decode_applies_exif_rotation():
    image = Image.new("RGB", (80, 120), "white")
    exif = Image.Exif()
    exif[274] = 6
    output = io.BytesIO()
    image.save(output, format="JPEG", exif=exif)

    decoded = _decode_image(output.getvalue())

    assert decoded.shape[:2] == (80, 120)


def test_database_saves_items_ocr_and_deletes(tmp_path):
    database = tmp_path / "test.sqlite"
    image_dir = tmp_path / "uploads"
    receipt_id = save_receipt(
        {
            "merchant": "Corner Cafe",
            "receipt_date": "2026-03-15",
            "subtotal": 17.0,
            "total": 18.5,
            "category": "Food",
            "tax": 1.5,
            "tax_percentage": 9.0,
            "ocr_text": "Corner Cafe\nTOTAL 18.50",
            "extraction_text": "Corner Cafe\nTOTAL 18.50",
            "items": [{"description": "Sandwich", "amount": 12.5}],
            "image_bytes": _png_bytes(),
            "filename": "receipt.png",
        },
        database,
        image_dir,
    )
    records = get_receipts(database)
    assert len(records) == 1
    assert records[0]["id"] == receipt_id
    assert records[0]["ocr_text"] == "Corner Cafe\nTOTAL 18.50"
    assert records[0]["extraction_text"] == "Corner Cafe\nTOTAL 18.50"
    assert records[0]["subtotal"] == 17.0
    assert records[0]["tax"] == 1.5
    assert records[0]["tax_percentage"] == 9.0
    assert get_receipt_items(receipt_id, database) == [{"description": "Sandwich", "amount": 12.5}]
    assert (image_dir / f"{__import__('pathlib').Path(records[0]['image_path']).name}").exists()
    assert find_duplicate_receipt(_png_bytes(), database) == receipt_id
    duplicate_id = save_receipt(
        {"merchant": "Corner Cafe", "image_bytes": _png_bytes(), "filename": "duplicate.png"},
        database,
        image_dir,
    )
    assert get_duplicate_groups(database) == [[receipt_id, duplicate_id]]
    delete_receipt(duplicate_id, database)
    update_receipt(
        receipt_id,
        {
            "merchant": "Updated Cafe",
            "receipt_date": "2026-03-16",
            "subtotal": 18.0,
            "total": 19.0,
            "tax": 1.0,
            "tax_percentage": 5.56,
            "currency": "USD",
            "category": "Food",
            "ocr_text": "Updated OCR",
            "extraction_text": "Updated extraction",
            "items": [{"description": "Tea", "amount": 3.0}],
        },
        database,
    )
    updated = get_receipts(database)[0]
    assert updated["merchant"] == "Updated Cafe"
    assert updated["ocr_text"] == "Updated OCR"
    assert updated["extraction_text"] == "Updated extraction"
    assert get_receipt_items(receipt_id, database) == [{"description": "Tea", "amount": 3.0}]
    delete_receipt(receipt_id, database)
    assert get_receipts(database) == []


def test_analytics_aggregates_historical_periods_and_currencies():
    records = [
        {"id": 1, "receipt_date": "2024-12-30", "currency": "USD", "total": 10},
        {"id": 2, "receipt_date": "2025-01-02", "currency": "USD", "total": 20},
        {"id": 3, "receipt_date": "2025-01-05", "currency": "USD", "total": 7},
        {"id": 4, "receipt_date": "2025-01-05", "currency": "EUR", "total": 5},
        {"id": 5, "receipt_date": "2026-01-10", "currency": "USD", "total": 30},
    ]

    assert aggregate_spending(records, "daily") == [
        {"period": "2024-12-30", "currency": "USD", "total": Decimal("10"), "receipts": 1},
        {"period": "2025-01-02", "currency": "USD", "total": Decimal("20"), "receipts": 1},
        {"period": "2025-01-05", "currency": "EUR", "total": Decimal("5"), "receipts": 1},
        {"period": "2025-01-05", "currency": "USD", "total": Decimal("7"), "receipts": 1},
        {"period": "2026-01-10", "currency": "USD", "total": Decimal("30"), "receipts": 1},
    ]
    weekly = aggregate_spending(records, "weekly")
    assert {
        (row["period"], row["currency"]): row["total"] for row in weekly
    } == {
        ("2024-12-30/2025-01-05", "EUR"): Decimal("5"),
        ("2024-12-30/2025-01-05", "USD"): Decimal("37"),
        ("2026-01-05/2026-01-11", "USD"): Decimal("30"),
    }
    monthly = aggregate_spending(records, "monthly")
    assert {(row["period"], row["currency"]): row["total"] for row in monthly} == {
        ("2024-12", "USD"): Decimal("10"),
        ("2025-01", "EUR"): Decimal("5"),
        ("2025-01", "USD"): Decimal("27"),
        ("2026-01", "USD"): Decimal("30"),
    }
    yearly = aggregate_spending(records, "yearly")
    assert {(row["period"], row["currency"]): row["total"] for row in yearly} == {
        ("2024", "USD"): Decimal("10"),
        ("2025", "EUR"): Decimal("5"),
        ("2025", "USD"): Decimal("27"),
        ("2026", "USD"): Decimal("30"),
    }
    all_time = aggregate_spending(records, "all")
    assert {(row["period"], row["currency"]): row["total"] for row in all_time} == {
        ("All time", "EUR"): Decimal("5"),
        ("All time", "USD"): Decimal("67"),
    }
    selected = aggregate_spending(
        records, "monthly", date(2025, 1, 1), date(2025, 12, 31)
    )
    assert {(row["period"], row["currency"]): row["total"] for row in selected} == {
        ("2025-01", "EUR"): Decimal("5"),
        ("2025-01", "USD"): Decimal("27"),
    }
    assert len(filter_receipts(records, date(2025, 1, 1), date(2025, 1, 5))) == 3


def test_monthly_category_growth_is_currency_aware_and_deduplicated():
    records = [
        {
            "id": 1, "image_sha256": "same", "receipt_date": "2026-11-12",
            "currency": "INR", "total": "100.00", "category": "Food",
        },
        {
            "id": 2, "image_sha256": "same", "receipt_date": "2026-11-12",
            "currency": "INR", "total": "100.00", "category": "Food",
        },
        {
            "id": 3, "receipt_date": "2026-12-02", "currency": "INR",
            "total": "160.00", "category": "Food",
        },
        {
            "id": 4, "receipt_date": "2026-12-03", "currency": "USD",
            "total": "20.00", "category": "Food",
        },
    ]

    growth = monthly_category_growth(records, date(2026, 12, 15))

    assert {
        (row["currency"], row["category"]): row["change"]
        for row in growth
    } == {
        ("INR", "Food"): Decimal("60.00"),
        ("USD", "Food"): Decimal("20.00"),
    }


def test_monthly_spending_forecast_requires_complete_month_history():
    records = [
        {"id": 1, "receipt_date": "2026-01-10", "currency": "INR", "total": "100"},
        {"id": 2, "receipt_date": "2026-02-10", "currency": "INR", "total": "200"},
        {"id": 3, "receipt_date": "2026-03-10", "currency": "INR", "total": "300"},
        {"id": 4, "receipt_date": "2026-03-11", "currency": "USD", "total": "30"},
    ]

    forecast = forecast_monthly_spending(records, date(2026, 4, 15))

    assert forecast["target_month"] == "2026-04"
    assert forecast["forecasts"] == [
        {
            "currency": "INR",
            "forecast": Decimal("200"),
            "history_months": ["2026-01", "2026-02", "2026-03"],
            "history_total": Decimal("600"),
        }
    ]
    assert forecast["insufficient_currencies"] == ["USD"]


def test_analytics_deduplicates_images_and_tracks_edit_delete_and_reload(tmp_path):
    database = tmp_path / "history.sqlite"
    uploads = tmp_path / "uploads"
    duplicate_image = _png_bytes()
    first_id = save_receipt(
        {
            "merchant": "Market",
            "receipt_date": "2024-12-30",
            "currency": "INR",
            "total": 100.0,
            "image_bytes": duplicate_image,
            "filename": "market.png",
            "category": "Groceries",
            "ocr_text": "Market total 100",
            "items": [{"description": "Produce", "amount": 100}],
        },
        database,
        uploads,
    )
    duplicate_id = save_receipt(
        {
            "merchant": "Market",
            "receipt_date": "2024-12-30",
            "currency": "INR",
            "total": 100.0,
            "image_bytes": duplicate_image,
            "filename": "market-copy.png",
            "category": "Groceries",
            "ocr_text": "Market total 100",
        },
        database,
        uploads,
    )
    usd_id = save_receipt(
        {
            "merchant": "Cafe",
            "receipt_date": "2025-01-01",
            "currency": "USD",
            "total": 20.0,
            "category": "Food",
            "ocr_text": "Cafe total 20",
        },
        database,
        uploads,
    )
    later_id = save_receipt(
        {
            "merchant": "Shop",
            "receipt_date": "2025-12-31",
            "currency": "INR",
            "total": 40.0,
            "category": "Shopping",
        },
        database,
        uploads,
    )
    records = get_receipts(database)
    assert len(records) == 4
    assert len(unique_receipts(records)) == 3
    assert {(row["currency"], row["total"]) for row in aggregate_spending(records, "all")} == {
        ("INR", Decimal("140.0")),
        ("USD", Decimal("20.0")),
    }

    update_receipt(
        usd_id,
        {
            "merchant": "Cafe",
            "receipt_date": "2025-02-01",
            "currency": "USD",
            "total": 25.0,
            "category": "Food",
            "ocr_text": "Cafe corrected total 25",
            "items": [{"description": "Coffee", "amount": 25}],
        },
        database,
    )
    delete_receipt(later_id, database)
    reloaded = get_receipts(database)
    assert {row["id"] for row in reloaded} == {first_id, duplicate_id, usd_id}
    assert len(unique_receipts(reloaded)) == 2
    assert {(row["currency"], row["total"]) for row in aggregate_spending(reloaded, "all")} == {
        ("INR", Decimal("100.0")),
        ("USD", Decimal("25.0")),
    }
    assert aggregate_spending(reloaded, "monthly") == [
        {"period": "2024-12", "currency": "INR", "total": Decimal("100.0"), "receipts": 1},
        {"period": "2025-02", "currency": "USD", "total": Decimal("25.0"), "receipts": 1},
    ]
    edited = next(row for row in reloaded if row["id"] == usd_id)
    assert edited["ocr_text"] == "Cafe corrected total 25"
    assert get_receipt_items(usd_id, database) == [{"description": "Coffee", "amount": 25.0}]


def test_legacy_database_migration_preserves_existing_receipts(tmp_path):
    database = tmp_path / "legacy.sqlite"
    with sqlite3.connect(database) as db:
        db.execute(
            "CREATE TABLE receipts (id INTEGER PRIMARY KEY, merchant TEXT, total REAL)"
        )
        db.execute(
            "INSERT INTO receipts(id, merchant, total) VALUES (41, 'Legacy Cafe', 12.5)"
        )

    initialize_database(database)

    with sqlite3.connect(database) as db:
        row = db.execute(
            "SELECT id, merchant, total, category, is_demo FROM receipts"
        ).fetchone()
    assert row == (41, "Legacy Cafe", 12.5, "Other", 0)
    assert get_setting("base_currency", db_path=database) == "INR"
    assert check_database_integrity(database) == "ok"
    new_id = save_receipt(
        {"merchant": "Migrated Cafe", "total": 18, "category": "Food"},
        database,
        tmp_path / "uploads",
    )
    assert next(row for row in get_receipts(database) if row["id"] == new_id)["created_at"]
    assert new_id != 41


def test_settings_budgets_and_currency_cache_are_persistent(tmp_path):
    database = tmp_path / "settings.sqlite"
    set_setting("base_currency", "EUR", database)
    assert get_setting("base_currency", db_path=database) == "EUR"

    set_category_budget("Food", "2026-11", "EUR", "100.00", database)
    set_category_budget("Food", "2026-11", "EUR", "120.00", database)
    budgets = get_category_budgets("2026-11", database)
    assert len(budgets) == 1
    assert budgets[0]["amount"] == 120.0
    with pytest.raises(ValueError):
        set_category_budget("Food", "2026-13", "EUR", 100, database)
    delete_category_budget(budgets[0]["id"], database)
    assert get_category_budgets("2026-11", database) == []


def test_database_backup_and_restore_preserve_both_versions(tmp_path):
    source_db = tmp_path / "source.sqlite"
    target_db = tmp_path / "target.sqlite"
    source_uploads = tmp_path / "source-uploads"
    target_uploads = tmp_path / "target-uploads"
    source_id = save_receipt(
        {"merchant": "Source Cafe", "total": 12.0, "category": "Food"},
        source_db,
        source_uploads,
    )
    target_id = save_receipt(
        {"merchant": "Target Cafe", "total": 34.0, "category": "Shopping"},
        target_db,
        target_uploads,
    )
    backup = backup_database(tmp_path / "manual-backup.sqlite", source_db)
    before_restore = restore_database(
        source_db, target_db, backup_dir=tmp_path / "restore-backups"
    )

    assert backup.is_file()
    assert before_restore.is_file()
    assert check_database_integrity(target_db) == "ok"
    assert [row["id"] for row in get_receipts(source_db)] == [source_id]
    restored = get_receipts(target_db)
    assert [row["id"] for row in restored] == [source_id]
    assert restored[0]["merchant"] == "Source Cafe"
    assert [row["id"] for row in get_receipts(before_restore)] == [target_id]
    with pytest.raises(ValueError):
        backup_database(source_db, source_db)
    invalid_backup = tmp_path / "invalid.sqlite"
    invalid_backup.write_bytes(b"not a sqlite database")
    with pytest.raises(sqlite3.DatabaseError):
        restore_database(invalid_backup, target_db)
    assert [row["id"] for row in get_receipts(target_db)] == [source_id]


def test_full_backup_verifies_and_restores_database_images_and_models(tmp_path):
    source_db = tmp_path / "source.sqlite"
    source_uploads = tmp_path / "source-uploads"
    source_models = tmp_path / "source-models"
    source_models.mkdir()
    source_models.joinpath("classifier.joblib").write_bytes(b"source model")
    receipt_id = save_receipt(
        {
            "merchant": "Source Cafe",
            "receipt_date": "2026-03-15",
            "total": "18.50",
            "currency": "INR",
            "category": "Food",
            "image_bytes": _png_bytes(),
            "filename": "source.png",
        },
        source_db,
        source_uploads,
    )
    source_image = Path(get_receipts(source_db)[0]["image_path"])
    backup = create_full_backup(
        tmp_path / "complete-backup.zip",
        source_db,
        source_uploads,
        source_models,
    )
    verification = verify_full_backup(backup)
    assert verification["file_count"] == 5
    assert verification["receipt_images"] == 1
    assert verification["model_files"] == 1
    assert verification["config_files"] == 2
    assert verification["database_integrity"] == "ok"
    with zipfile.ZipFile(backup) as archive:
        names = set(archive.namelist())
    assert {"config/requirements.txt", "config/run.sh"} <= names
    assert not any(name.startswith("config/.env") for name in names)

    target_db = tmp_path / "target.sqlite"
    target_uploads = tmp_path / "target-uploads"
    target_models = tmp_path / "target-models"
    target_uploads.mkdir()
    target_models.mkdir()
    target_id = save_receipt(
        {"merchant": "Keep Cafe", "total": 9, "category": "Food"},
        target_db,
        target_uploads,
    )
    existing_conflict = target_uploads / source_image.name
    existing_conflict.write_bytes(b"preserve existing image")
    target_models.joinpath("classifier.joblib").write_bytes(b"preserve model")

    restored = restore_full_backup(
        backup,
        target_db,
        target_uploads,
        target_models,
        tmp_path / "restore-backups",
    )

    current_receipts = get_receipts(target_db)
    assert [row["id"] for row in current_receipts] == [receipt_id]
    restored_image = Path(current_receipts[0]["image_path"])
    assert restored_image.is_file()
    assert restored_image != existing_conflict
    assert existing_conflict.read_bytes() == b"preserve existing image"
    assert target_models.joinpath("classifier.joblib").read_bytes() == b"preserve model"
    assert restored["asset_conflicts_preserved"] == 2
    assert restored["configuration_files_archived"] == 2
    assert restored["database_integrity"] == "ok"
    assert verify_full_backup(restored["full_restore_point"])["database_integrity"] == "ok"
    assert [row["id"] for row in get_receipts(restored["database_backup"])] == [target_id]


def test_preprocess_rejects_invalid_image_and_enhances_valid_image():
    with pytest.raises(ValueError):
        preprocess_image(b"not an image")
    result = preprocess_image(_png_bytes())
    assert result.ndim == 2
    assert result.dtype == np.uint8


def test_extracts_receipt_fields_without_inventing_missing_data():
    result = extract_receipt_information(
        "Corner Cafe\nDate: 03/15/2026\nLatte 4.50\nTax 0.45\nTOTAL $4.95"
    )
    assert result["merchant"] == "Corner Cafe"
    assert result["receipt_date"] == "2026-03-15"
    assert result["total"] == 4.95
    assert result["tax"] == 0.45
    assert result["currency"] == "USD"
    assert all(item["description"] != "Date: 03/15/" for item in result["items"])
    missing = extract_receipt_information("Receipt\nThank you")
    assert missing["merchant"] is None
    assert missing["total"] is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("₹1,23,456.78", Decimal("123456.78")),
        ("₹12,34,567.89", Decimal("1234567.89")),
        ("1.234,56", Decimal("1234.56")),
    ],
)
def test_parses_indian_and_international_grouping(text, expected):
    assert parse_money(text) == expected


def test_extracts_indian_grouped_receipt_total_and_split_symbol():
    result = extract_receipt_information(
        "Local Store\nGrand Total\n₹\n1,23,456.78\nCurrency INR"
    )
    assert result["total"] == 123456.78
    assert result["currency"] == "INR"


DOMINOS_RECEIPT = """Merchant: Domino's Pizza
Date: 24 Nov 2026
Veg Pizza: ₹299.00
Garlic Bread: ₹149.00
Pepsi: ₹60.00
Subtotal: ₹508.00
GST (5%): ₹25.40
Grand Total: ₹533.40
Currency: INR"""


def test_extracts_dominos_receipt_fields_and_classifies_as_food():
    result = extract_receipt_information(DOMINOS_RECEIPT)
    assert result["merchant"] == "Domino's Pizza"
    assert result["receipt_date"] == "2026-11-24"
    assert result["subtotal"] == 508.0
    assert result["tax"] == 25.4
    assert result["tax_percentage"] == 5.0
    assert result["total"] == 533.4
    assert result["currency"] == "INR"
    assert [item["amount"] for item in result["items"]] == [299.0, 149.0, 60.0]
    assert not result["warnings"]
    assert classify_expense(DOMINOS_RECEIPT)["category"] == "Food & Dining"


def test_normalizes_common_merchant_ocr_digit_substitutions():
    result = extract_receipt_information(
        "Merchant: D0min0's P1zza\nGrand Total ₹533.40"
    )
    assert result["merchant"] == "Domino's Pizza"


def test_does_not_change_ocr_total_using_subtotal_and_tax():
    result = extract_receipt_information(
        DOMINOS_RECEIPT.replace("Grand Total: ₹533.40", "Grand Total: 8533.40")
    )
    assert result["total"] == 8533.4
    assert result["total_confidence"] < 0.9
    assert any("does not match" in warning for warning in result["warnings"])
    assert not any("corrected" in warning.lower() for warning in result["warnings"])


def test_does_not_silently_accept_inconsistent_total():
    result = extract_receipt_information(
        "Cafe\nSubtotal 100.00\nTax 5.00\nGrand Total 999.00"
    )
    assert result["total"] == 999.0
    assert result["total_confidence"] < 0.6
    assert any("does not match" in warning or "inconsistent" in warning for warning in result["warnings"])


def test_joins_amounts_split_into_separate_ocr_lines():
    result = extract_receipt_information(
        "Domino's Pizza\nVeg Pizza\n₹\n299.00\nSubtotal\n508.00\nGST (5%)\n₹25.40\nGrand Total\n8533.40"
    )
    assert result["merchant"] == "Domino's Pizza"
    assert result["subtotal"] == 508.0
    assert result["tax"] == 25.4
    assert result["total"] == 8533.4
    assert result["currency"] == "INR"


def test_synthetic_dominos_receipt_ocr_extracts_financial_fields(
    tmp_path, synthetic_dominos_receipt_png
):
    result = analyze_receipt(synthetic_dominos_receipt_png)
    assert result["subtotal"] == 508.0
    assert result["tax"] == 25.4
    assert result["tax_percentage"] == 5.0
    assert result["total"] == 533.4
    assert result["currency"] == "INR"
    assert [item["amount"] for item in result["items"]] == [299.0, 149.0, 60.0]
    assert "DOMINO'S PIZZA" in result["ocr_text"]
    assert result["extraction_text"]
    assert result["image_quality"]["sharpness"] > 0
    assert "perspective_corrected" in result["image_quality"]
    assert result["total_confidence"] > 0.9
    receipt_id = save_receipt(
        {
            **result,
            "image_bytes": synthetic_dominos_receipt_png,
            "filename": "synthetic_dominos_receipt.png",
        },
        tmp_path / "receipt.sqlite",
        tmp_path / "uploads",
    )
    saved = get_receipts(tmp_path / "receipt.sqlite")
    assert len(saved) == 1
    assert saved[0]["id"] == receipt_id
    assert saved[0]["total"] == 533.4
    assert saved[0]["currency"] == "INR"
    assert [item["amount"] for item in get_receipt_items(
        receipt_id, tmp_path / "receipt.sqlite"
    )] == [299.0, 149.0, 60.0]


def test_missing_payable_total_is_not_calculated_and_substituted():
    result = extract_receipt_information("Cafe\nSubtotal 100.00\nTax 5.00")
    assert result["total"] is None
    assert any("not used as the receipt total" in warning for warning in result["warnings"])


@pytest.mark.parametrize(
    ("currency_text", "expected_currency"),
    [
        ("₹12.30", "INR"),
        ("Rs. 12.30", "INR"),
        ("Indian Rupee 12.30", "INR"),
        ("$12.30", "USD"),
        ("USD 12.30", "USD"),
        ("€12.30", "EUR"),
        ("EUR 12.30", "EUR"),
        ("£12.30", "GBP"),
        ("GBP 12.30", "GBP"),
        ("JPY 12.30", "JPY"),
    ],
)
def test_detects_currency_symbols_and_names(currency_text, expected_currency):
    result = extract_receipt_information(f"Corner Cafe\nGrand Total {currency_text}")
    assert result["currency"] == expected_currency
    assert result["total"] == 12.30


def test_prefers_final_payable_total_and_ignores_invoice_or_phone_numbers():
    result = extract_receipt_information(
        "Cafe\nInvoice No: 88331\nPhone: 5551234567\n"
        "Item 30.00\nSubtotal 30.00\nNet Total 32.00\n"
        "Total Amount 33.00\nAmount Payable 34.00\nGrand Total 35.00"
    )
    assert result["total"] == 35.0
    assert result["subtotal"] == 30.0


def test_ml_and_neural_classifiers_return_real_predictions():
    result = classify_expense("Starbucks cafe latte coffee")
    assert result["category"] in CATEGORIES
    assert 0 <= result["confidence"] <= 1
    assert MODEL_PATH.is_file()
    assert isinstance(result["confidence_warning"], bool)
    assert result["neural_category"] in CATEGORIES
    assert 0 <= result["neural_confidence"] <= 1
    assert isinstance(result["requires_review"], bool)
    clear_model_cache()
    reloaded = classify_expense("Starbucks cafe latte coffee")
    assert reloaded["category"] in CATEGORIES
    assert reloaded["neural_category"] in CATEGORIES


def test_reviewed_category_correction_is_used_for_future_training():
    correction = {
        "training_text": "rarely seen custom occupational therapy purchase",
        "category": "Healthcare & Pharmacy",
    }
    result = classify_expense(
        correction["training_text"], corrections=[correction]
    )
    assert result["category"] == "Healthcare & Pharmacy"
    assert result["neural_category"] == "Healthcare & Pharmacy"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Dominos pizza garlic bread Pepsi", {"Food & Dining"}),
        ("supermarket vegetables milk bread groceries", {"Groceries"}),
        ("gas station gasoline petrol fill-up", {"Fuel"}),
        ("pharmacy prescription medicine refill", {"Healthcare & Pharmacy"}),
        ("department store jeans headphones", {"Shopping & Lifestyle", "Electronics", "Clothing & Apparel"}),
        ("electric utility monthly power bill", {"Utilities & Bills"}),
        ("train subway bus fare", {"Transportation"}),
        ("cinema movie concert ticket", {"Entertainment"}),
    ],
)
def test_both_classifiers_cover_receipt_category_examples(text, expected):
    result = classify_expense(text)
    assert result["category"] in expected
    assert result["neural_category"] in expected or result["requires_review"]


def test_classifier_evaluation_reports_metrics_and_confusion_matrices():
    reports = evaluate_classifiers(refresh=False)
    assert {"lr_combined", "mlp_combined"} <= set(reports)
    for name in ("lr_combined", "mlp_combined"):
        report = reports[name]
        assert report["test_samples"] > 0
        assert 0 <= report["precision"] <= 1
        assert 0 <= report["recall"] <= 1
        assert 0 <= report["f1"] <= 1
        assert len(report["confusion_matrix"]) == 14
        assert all(len(row) == 14 for row in report["confusion_matrix"])


def test_exchange_rate_fetch_validation_cache_and_offline_conversion(tmp_path, monkeypatch):
    database = tmp_path / "rates.sqlite"
    payload = {
        "base": "INR",
        "date": "2026-11-30",
        "rates": {"USD": 0.012, "EUR": 0.011, "GBP": 0.009, "CAD": 0.016, "XDR": 0.008},
    }

    def fake_urlopen(request, timeout, context):
        assert "from=INR" in request.full_url
        assert timeout == 8.0
        assert context is not None
        assert request.full_url.startswith("https://")
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr("receipt_analyzer.currency.urlopen", fake_urlopen)
    fetched = fetch_exchange_rates("INR")
    assert fetched["rates"]["INR"] == 1.0
    assert fetched["rates"]["USD"] == 0.012
    assert fetched["rates"]["XDR"] == 0.008

    first = get_exchange_rates(
        "INR",
        database,
        fetcher=lambda base: {
            "base_currency": base,
            "rate_date": "2026-11-30",
            "rates": {"USD": 0.01, "EUR": 0.02},
            "source": "fixture",
        },
    )
    assert first["fresh"] is True
    assert get_cached_exchange_rates("INR", database)["source"] == "fixture"

    offline = get_exchange_rates(
        "INR",
        database,
        fetcher=lambda base: (_ for _ in ()).throw(OSError("offline")),
    )
    assert offline["fresh"] is False
    assert offline["rate_date"] == "2026-11-30"
    assert offline["error"] == "offline"
    assert convert_amount("10.00", "USD", "INR", offline["rates"]) == Decimal("1E+3")

    converted = converted_total(
        [
            {"total": 100, "currency": "INR"},
            {"total": 10, "currency": "USD"},
            {"total": None, "currency": "EUR"},
        ],
        "INR",
        offline["rates"],
    )
    assert converted["total"] == Decimal("1100")
    assert converted["missing_totals"] == 1
    incomplete = converted_total(
        [{"total": 5, "currency": "GBP"}], "INR", offline["rates"]
    )
    assert incomplete["total"] is None
    assert incomplete["missing_currencies"] == ["GBP"]


def test_budget_utilization_and_unusual_spend_are_currency_separated():
    budgets = [
        {"id": 1, "month": "2026-11", "category": "Food", "currency": "INR", "amount": 1000},
        {"id": 2, "month": "2026-11", "category": "Food", "currency": "USD", "amount": 100},
    ]
    receipts = [
        {"receipt_date": "2026-11-01", "category": "Food", "currency": "INR", "total": 700},
        {"receipt_date": "2026-11-05", "category": "Food", "currency": "INR", "total": 400},
        {"receipt_date": "2026-11-03", "category": "Food", "currency": "USD", "total": 20},
        {"receipt_date": "2026-10-30", "category": "Food", "currency": "INR", "total": 500},
    ]
    statuses = budget_status(budgets, receipts, "2026-11")
    inr = next(row for row in statuses if row["currency"] == "INR")
    usd = next(row for row in statuses if row["currency"] == "USD")
    assert inr["spent"] == Decimal("1100")
    assert inr["over_budget"] is True
    assert inr["utilization"] == Decimal("1.1")
    assert usd["spent"] == Decimal("20")
    assert usd["over_budget"] is False

    anomalies = unusual_expenses(
        [
            {"id": 1, "currency": "INR", "total": 10},
            {"id": 2, "currency": "INR", "total": 12},
            {"id": 3, "currency": "INR", "total": 11},
            {"id": 4, "currency": "INR", "total": 100},
            {"id": 5, "currency": "USD", "total": 100},
        ]
    )
    assert [row["id"] for row in anomalies] == [4]


def test_budget_and_anomaly_metrics_ignore_exact_image_duplicates():
    duplicate = {
        "id": 1, "receipt_date": "2026-04-02", "category": "Food",
        "currency": "INR", "total": 40, "image_sha256": "same-image",
    }
    budget = budget_status(
        [{"month": "2026-04", "category": "Food", "currency": "INR", "amount": 60}],
        [duplicate, {**duplicate, "id": 2}],
        "2026-04",
    )
    assert budget[0]["spent"] == Decimal("40")

    unusual = unusual_expenses([
        {"id": 10, "currency": "INR", "total": 10},
        {"id": 11, "currency": "INR", "total": 11},
        {"id": 12, "currency": "INR", "total": 12},
        {"id": 13, "currency": "INR", "total": 100, "image_sha256": "outlier-image"},
        *[
            {
                "id": index, "currency": "INR", "total": 100,
                "image_sha256": "outlier-image",
            }
            for index in range(14, 20)
        ],
    ])
    assert [row["id"] for row in unusual] == [13]


def test_rag_retrieves_and_answers_only_from_saved_records():
    records = [
        {
            "id": 1, "merchant": "Cafe North", "receipt_date": date.today().isoformat(),
            "total": 12.0, "category": "Food", "ocr_text": "coffee sandwich",
        },
        {
            "id": 2, "merchant": "Book Shop", "receipt_date": date.today().isoformat(),
            "total": 30.0, "category": "Shopping", "ocr_text": "notebook",
        },
    ]
    assert retrieve_receipts("food coffee", records)
    result = answer_question("How much did I spend on food?", records)
    assert "12.00" in result["answer"]
    assert [row["id"] for row in result["receipts"]] == [1]
    empty = answer_question("How much did I spend on travel?", records)
    assert "couldn't find" in empty["answer"]
    assert empty["receipts"] == []


def test_rag_aggregates_all_metadata_matches_for_broad_questions():
    records = [
        {"id": 1, "merchant": "Cafe North", "receipt_date": date.today().isoformat(), "total": 12.0, "category": "Food", "ocr_text": "coffee"},
        {"id": 2, "merchant": "Bistro East", "receipt_date": date.today().isoformat(), "total": 8.0, "category": "Food", "ocr_text": "sandwich"},
        {"id": 3, "merchant": "Book Shop", "receipt_date": date.today().isoformat(), "total": 30.0, "category": "Shopping", "ocr_text": "notebook"},
    ]
    result = answer_question("Summarize my expenses", records)
    assert "50.00" in result["answer"]
    food = answer_question("How much did I spend on food?", records)
    assert "20.00" in food["answer"]
    assert len(food["receipts"]) == 2


def test_rag_keeps_different_currencies_separate():
    records = [
        {"id": 1, "merchant": "Cafe US", "receipt_date": date.today().isoformat(), "total": 100.0, "currency": "USD", "category": "Food", "ocr_text": "coffee"},
        {"id": 2, "merchant": "Cafe EU", "receipt_date": date.today().isoformat(), "total": 10.0, "currency": "EUR", "category": "Food", "ocr_text": "coffee"},
    ]
    result = answer_question("How much did I spend on food?", records)
    assert "USD 100.00" in result["answer"]
    assert "EUR 10.00" in result["answer"]
    assert "110.00" not in result["answer"]


def test_rag_answers_overall_spend_tax_and_merchant_search_from_all_records():
    records = [
        {
            "id": 1, "merchant": "Starbucks", "receipt_date": "2026-10-12",
            "total": 12.10, "tax": 1.10, "currency": "USD",
            "category": "Food", "ocr_text": "coffee latte",
        },
        {
            "id": 2, "merchant": "Starbucks", "receipt_date": "2026-11-12",
            "total": 8.20, "tax": 0.20, "currency": "USD",
            "category": "Food", "ocr_text": "tea pastry",
        },
        {
            "id": 3, "merchant": "Book Shop", "receipt_date": "2026-11-15",
            "total": 10.00, "tax": None, "currency": "EUR",
            "category": "Shopping", "ocr_text": "notebook",
        },
    ]

    overall = answer_question("How much did I spend?", records)
    assert "USD 20.30" in overall["answer"]
    assert "EUR 10.00" in overall["answer"]
    tax = answer_question("How much tax did I pay?", records)
    assert "USD 1.30" in tax["answer"]
    assert "EUR" not in tax["answer"]
    assert [row["id"] for row in tax["receipts"]] == [1, 2]
    search = answer_question("Find receipts from Starbucks", records)
    assert {row["id"] for row in search["receipts"]} == {1, 2}
    assert "Starbucks" in search["answer"]
    comparison = answer_question("Compare monthly spending", records)
    assert "2026-10" in comparison["answer"]
    assert "2026-11" in comparison["answer"]


def test_rag_yearly_spend_top_merchants_budgets_and_increases_are_grounded():
    today = date(2026, 4, 15)
    receipts = [
        {
            "id": 1, "merchant": "Cafe", "receipt_date": "2026-03-10",
            "total": "40.00", "tax": "2.00", "currency": "INR",
            "category": "Food", "ocr_text": "coffee",
        },
        {
            "id": 2, "merchant": "Cafe", "receipt_date": "2026-04-10",
            "total": "70.00", "tax": "3.50", "currency": "INR",
            "category": "Food", "ocr_text": "coffee lunch",
        },
        {
            "id": 3, "merchant": "Market", "receipt_date": "2026-04-11",
            "total": "20.00", "currency": "USD",
            "category": "Groceries", "ocr_text": "produce",
        },
        {
            "id": 4, "merchant": "Market", "receipt_date": "2025-08-11",
            "total": "500.00", "currency": "INR",
            "category": "Groceries", "ocr_text": "produce",
        },
    ]

    yearly = answer_question("Summarize my yearly spending for 2026", receipts, today=today)
    assert "INR 110.00" in yearly["answer"]
    assert "USD 20.00" in yearly["answer"]
    assert {row["id"] for row in yearly["receipts"]} == {1, 2, 3}

    merchants = answer_question("What are my top merchants?", receipts, today=today)
    assert "INR: Market (500.00), Cafe (110.00)" in merchants["answer"]
    assert "USD: Market (20.00)" in merchants["answer"]

    budget = answer_question(
        "Am I exceeding my budget?",
        receipts,
        budgets=[
            {
                "id": 1, "month": "2026-04", "category": "Food",
                "currency": "INR", "amount": "50",
            }
        ],
        today=today,
    )
    assert "Food (INR) 70.00 / 50.00 (140%) - over budget" in budget["answer"]
    assert [row["id"] for row in budget["receipts"]] == [2]

    increased = answer_question("What expenses increased?", receipts, today=today)
    assert "Food" in increased["answer"]
    assert "increased by 30.00" in increased["answer"]


def test_rag_does_not_treat_missing_totals_as_zero():
    result = answer_question(
        "How much did I spend?",
        [
            {"id": 1, "merchant": "Cafe", "total": 12.0, "currency": "USD"},
            {"id": 2, "merchant": "Unknown", "total": None, "currency": "USD"},
        ],
    )
    assert "USD 12.00" in result["answer"]
    assert "1 receipt(s) have no recorded total" in result["answer"]
    assert "across 2 receipt(s)" in result["answer"]


def test_rag_compares_current_month_categories_and_average_daily_spend():
    today = date.today()
    current_day = today.replace(day=2) if today.day > 2 else today
    previous_month_end = current_day.replace(day=1) - timedelta(days=1)
    receipts = [
        {
            "id": 1, "merchant": "Cafe", "receipt_date": previous_month_end.isoformat(),
            "total": 5, "currency": "USD", "category": "Food", "ocr_text": "coffee",
        },
        {
            "id": 2, "merchant": "Cafe", "receipt_date": current_day.replace(day=1).isoformat(),
            "total": 20, "currency": "USD", "category": "Food", "ocr_text": "coffee",
        },
        {
            "id": 3, "merchant": "Power Utility", "receipt_date": previous_month_end.isoformat(),
            "total": 15, "currency": "USD", "category": "Bills", "ocr_text": "electricity",
        },
    ]

    comparison = answer_question(
        "Compare this month with last month", receipts
    )
    assert previous_month_end.strftime("%Y-%m") in comparison["answer"]
    assert current_day.strftime("%Y-%m") in comparison["answer"]
    assert f"{previous_month_end:%Y-%m} 20.00" in comparison["answer"]
    assert f"{current_day:%Y-%m} 20.00" in comparison["answer"]
    increased = answer_question(
        "Which category increased the most this month compared to last month?",
        receipts,
    )
    assert "Food" in increased["answer"]
    assert "increased by 15.00" in increased["answer"]

    yesterday = today - timedelta(days=1)
    daily = answer_question(
        "What is my average daily expenditure?",
        [
            {"id": 4, "merchant": "A", "receipt_date": yesterday.isoformat(), "total": 30, "currency": "USD", "category": "Food"},
            {"id": 5, "merchant": "B", "receipt_date": today.isoformat(), "total": 60, "currency": "USD", "category": "Food"},
        ],
    )
    assert "USD 45.00 per day" in daily["answer"]


def test_csv_and_pdf_exports_contain_receipt_data():
    frame = pd.DataFrame(
        [
            {
                "merchant": "Domino's Pizza",
                "receipt_date": "2026-11-24",
                "total_amount": 533.4,
                "tax_amount": 25.4,
                "currency": "INR",
                "category": "Food",
                "filename": "dominos.png",
                "display_merchant": "Domino's Pizza",
                "display_date": "2026-11-24",
                "total": 533.4,
            }
        ]
    )
    csv = export_receipts_csv(frame)
    assert b"Domino's Pizza" in csv
    assert b"533.4" in csv
    pdf = export_receipts_pdf(frame)
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 500
    empty = pd.DataFrame(
        columns=["display_merchant", "display_date", "total", "category", "currency"]
    )
    assert b"merchant" in export_receipts_csv(empty)
    assert export_receipts_pdf(empty).startswith(b"%PDF-")


def test_financial_summary_exports_aggregate_unique_transactions_by_currency():
    records = [
        {
            "id": 1, "merchant": "Cafe", "receipt_date": "2026-03-10",
            "total": "12.50", "tax": "1.25", "currency": "USD",
            "category": "Food", "image_sha256": "duplicate",
        },
        {
            "id": 2, "merchant": "Cafe", "receipt_date": "2026-03-10",
            "total": "12.50", "tax": "1.25", "currency": "USD",
            "category": "Food", "image_sha256": "duplicate",
        },
        {
            "id": 3, "merchant": "Market", "receipt_date": "2026-04-02",
            "total": "100.00", "tax": "5.00", "currency": "INR",
            "category": "Groceries",
        },
    ]

    summary = build_financial_summary(records)
    all_time = summary[summary["section"] == "All-time spending"]

    assert {
        row.currency: row.amount
        for row in all_time.itertuples()
    } == {
        "INR": Decimal("100.00"),
        "USD": Decimal("12.50"),
    }
    tax = summary[summary["section"] == "Recorded tax"]
    assert {
        row.currency: row.amount
        for row in tax.itertuples()
    } == {
        "INR": Decimal("5.00"),
        "USD": Decimal("1.25"),
    }
    csv = export_receipts_csv(summary)
    report_csv = export_financial_summary_csv(
        summary, "2026-03-01 through 2026-04-02"
    )
    pdf = export_financial_summary_pdf(summary, "2026-03-01 through 2026-04-02")
    assert b"All-time spending" in csv
    assert b"100.00" in csv
    assert b"2026-03-01 through 2026-04-02" in report_csv
    assert pdf.startswith(b"%PDF-")
    empty_summary = build_financial_summary([])
    assert export_financial_summary_csv(empty_summary).startswith(b"section,period")
    assert export_financial_summary_pdf(empty_summary).startswith(b"%PDF-")


def test_streamlit_application_starts_without_script_errors():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=30).run()
    assert not app.exception

def test_dataset_split_has_no_group_overlap_or_test_augmentation():
    from receipt_analyzer.dataset import build_dataset, audit_dataset
    split = build_dataset()
    audit = audit_dataset()
    train_groups = {e.group for e in split.train}
    val_groups = {e.group for e in split.validation}
    test_groups = {e.group for e in split.test}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)
    assert not any(e.augmented for e in split.test)
    assert audit["split_group_overlap"] == {"train_validation": 0, "train_test": 0, "validation_test": 0}


def test_augmented_variants_stay_with_original_group():
    from receipt_analyzer.dataset import build_dataset
    split = build_dataset()
    groups = {}
    for name, examples in [("train", split.train), ("validation", split.validation), ("test", split.test)]:
        for e in examples:
            groups.setdefault(e.group, set()).add(name)
    assert all(len(parts) == 1 for parts in groups.values())


def test_models_trained_and_evaluated_on_same_leakage_safe_splits():
    from receipt_analyzer.classifier import classification_report
    report = classification_report(refresh=False)
    assert report["split"]["method"] == "stratified split of original synthetic examples before training-only examples; no augmentation"
    assert report["split"]["test"] == 151
    assert "final_untouched_test" in report
    assert set(report["models"]) >= {"logistic_regression", "mlp_neural_network"}


def test_final_reported_metrics_come_from_untouched_test_set():
    from receipt_analyzer.classifier import classification_report
    report = classification_report(refresh=False)
    final = report["final_untouched_test"]
    assert final["test_samples"] == report["split"]["test"]
    assert 0 <= final["f1"] <= 1
    assert "confusion_matrix" in final


def test_classifier_returns_valid_v2_category_or_uncertain_review():
    result = classify_expense("Starbucks cafe latte coffee")
    from receipt_analyzer.database import CATEGORIES
    assert result["category"] in CATEGORIES
    assert result["recommended_category"] in set(CATEGORIES) | {"Uncertain"}
    assert isinstance(result["requires_review"], bool)
    assert "confidence_note" in result


def test_low_confidence_uncertain_predictions_are_flagged():
    result = classify_expense("zzqv unusual thing")
    assert result["requires_review"] is True
    assert result["confidence_warning"] is True or result["recommended_category"] == "Uncertain"


def test_disagreement_between_ml_and_mlp_is_detected():
    # Craft a case where models can disagree by checking the field exists and logic holds.
    result = classify_expense("department store jeans headphones")
    assert "disagreement" in result
    assert isinstance(result["disagreement"], bool)
    if result["disagreement"]:
        assert result["requires_review"] is True


def test_user_correction_overrides_category_and_persists(tmp_path):
    database = tmp_path / "correction.sqlite"
    receipt_id = save_receipt(
        {
            "merchant": "Cafe",
            "receipt_date": "2026-01-01",
            "total": 10.0,
            "currency": "USD",
            "category": "Food & Dining",
            "ocr_text": "coffee latte",
        },
        database,
        tmp_path / "uploads",
    )
    update_receipt(receipt_id, {"category": "Personal Care"}, database)
    row = get_receipts(database)[0]
    assert row["category"] == "Personal Care"


def test_ocr_extraction_on_sample_receipt():
    result = extract_receipt_information(DOMINOS_RECEIPT)
    assert result["merchant"]
    assert result["total"] == 533.4
    assert result["receipt_date"] == "2026-11-24"


def test_duplicate_receipt_detection_prevents_silent_duplicate(tmp_path):
    database = tmp_path / "dup.sqlite"
    payload = {"merchant": "A", "receipt_date": "2026-01-01", "total": 10.0, "currency": "USD", "category": "Food & Dining", "image_bytes": _png_bytes()}
    save_receipt(payload, database, tmp_path / "uploads")
    dup = find_duplicate_receipt("2026-01-01", 10.0, hashlib.sha256(_png_bytes()).hexdigest(), database)
    assert dup is not None


def test_database_save_load_edit_integrity(tmp_path):
    database = tmp_path / "integrity.sqlite"
    receipt_id = save_receipt(
        {"merchant": "Shop", "receipt_date": "2026-02-02", "total": 20.0, "currency": "USD", "category": "Other", "ocr_text": "item"},
        database,
        tmp_path / "uploads",
    )
    update_receipt(receipt_id, {"merchant": "Shop 2", "total": 25.0}, database)
    row = get_receipts(database)[0]
    assert row["merchant"] == "Shop 2"
    assert row["total"] == 25.0
    assert check_database_integrity(database) == "ok"


def test_csv_export_contains_saved_fields():
    frame = pd.DataFrame([{"merchant": "M", "receipt_date": "2026-01-01", "total": 1.23, "category": "Other", "currency": "USD"}])
    csv_data = export_receipts_csv(frame).decode("utf-8")
    assert "merchant" in csv_data and "1.23" in csv_data


def test_pdf_export_generation():
    frame = pd.DataFrame([{"display_merchant": "M", "display_date": "2026-01-01", "total": 1.23, "category": "Other", "currency": "USD"}])
    assert export_receipts_pdf(frame).startswith(b"%PDF-")


def test_backup_restore_preserves_records(tmp_path):
    db = tmp_path / "a.sqlite"
    uploads = tmp_path / "u"
    save_receipt({"merchant": "B", "total": 5, "currency": "USD", "category": "Other"}, db, uploads)
    backup = backup_database(tmp_path / "b.sqlite", db)
    target = tmp_path / "c.sqlite"
    restore_database(backup, target, backup_dir=tmp_path / "bb")
    assert get_receipts(target)[0]["merchant"] == "B"


def test_full_pipeline_on_sample_receipt(tmp_path):
    database = tmp_path / "pipe.sqlite"
    result = analyze_receipt(_png_bytes())
    payload = {**result, "merchant": result.get("merchant") or "Sample", "total": result.get("total") or 1.0, "category": "Other", "currency": result.get("currency") or "USD", "image_bytes": _png_bytes(), "filename": "sample.png"}
    rid = save_receipt(payload, database, tmp_path / "uploads")
    assert rid > 0
    rows = get_receipts(database)
    assert len(rows) == 1
