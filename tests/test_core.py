from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from receipt_analyzer.classifier import (
    MODEL_PATH,
    classify_expense,
    clear_model_cache,
    evaluate_classifiers,
)
from receipt_analyzer.database import (
    delete_receipt,
    find_duplicate_receipt,
    get_duplicate_groups,
    get_receipt_items,
    get_receipts,
    save_receipt,
    update_receipt,
)
from receipt_analyzer.exports import export_receipts_csv, export_receipts_pdf
from receipt_analyzer.processing import (
    _decode_image,
    analyze_receipt,
    extract_receipt_information,
    preprocess_image,
)
from receipt_analyzer.rag import answer_question, retrieve_receipts


def _png_bytes() -> bytes:
    image = np.full((120, 80, 3), 255, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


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
    assert classify_expense(DOMINOS_RECEIPT)["category"] == "Food"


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


def test_dominos_image_ocr_separates_rupee_glyph_from_amounts():
    image_path = (
        Path(__file__).resolve().parents[1]
        / "data/uploads/6d7f693856cc47c7865bf9d579e69922.png"
    )
    if not image_path.is_file():
        pytest.skip("Private real-receipt regression image is not included in the repository.")
    result = analyze_receipt(image_path.read_bytes())
    assert result["subtotal"] == 508.0
    assert result["tax"] == 25.4
    assert result["tax_percentage"] == 5.0
    assert result["total"] == 533.4
    assert result["currency"] == "INR"
    assert [item["amount"] for item in result["items"]] == [299.0, 149.0, 60.0]
    assert result["ocr_text"] != result["extraction_text"]
    assert result["image_quality"]["sharpness"] > 0
    assert "perspective_corrected" in result["image_quality"]
    assert any("second OCR pass" in warning for warning in result["warnings"])
    assert result["total_confidence"] > 0.9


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
    assert result["category"] == "Food"
    assert 0 <= result["confidence"] <= 1
    assert MODEL_PATH.is_file()
    assert isinstance(result["confidence_warning"], bool)
    assert result["neural_category"] in {
        "Food", "Groceries", "Transport", "Shopping", "Healthcare",
        "Entertainment", "Bills", "Education", "Travel", "Other",
    }
    assert 0 <= result["neural_confidence"] <= 1
    clear_model_cache()
    reloaded = classify_expense("Starbucks cafe latte coffee")
    assert reloaded["category"] == result["category"]
    assert reloaded["neural_category"] == result["neural_category"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Dominos pizza garlic bread Pepsi", "Food"),
        ("supermarket vegetables milk bread groceries", "Groceries"),
        ("gas station gasoline petrol fill-up", "Transport"),
        ("pharmacy prescription medicine refill", "Healthcare"),
        ("department store jeans headphones", "Shopping"),
        ("electric utility monthly power bill", "Bills"),
        ("train subway bus fare", "Transport"),
        ("cinema movie concert ticket", "Entertainment"),
    ],
)
def test_both_classifiers_cover_receipt_category_examples(text, expected):
    result = classify_expense(text)
    assert result["category"] == expected
    assert result["neural_category"] == expected


def test_classifier_evaluation_reports_metrics_and_confusion_matrices():
    reports = evaluate_classifiers()
    assert set(reports) == {"logistic_regression", "mlp_neural_network"}
    for report in reports.values():
        assert report["test_samples"] > 0
        assert 0 <= report["precision"] <= 1
        assert 0 <= report["recall"] <= 1
        assert 0 <= report["f1"] <= 1
        assert len(report["confusion_matrix"]) == 10
        assert all(len(row) == 10 for row in report["confusion_matrix"])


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


def test_streamlit_application_starts_without_script_errors():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
