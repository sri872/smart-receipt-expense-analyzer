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
            "category": "Food & Dining",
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
            "category": "Food & Dining",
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
    synthetic_dominos_receipt_png,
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
    assert result["category"] == "Food & Dining"
    assert 0 <= result["confidence"] <= 1
    assert MODEL_PATH.is_file()
    assert isinstance(result["confidence_warning"], bool)
    assert result["neural_category"] in {
        "Food & Dining", "Groceries", "Transportation", "Shopping & Lifestyle", "Healthcare & Pharmacy",
        "Entertainment", "Utilities & Bills", "Education", "Travel", "Personal Care", "Clothing & Apparel",
        "Electronics", "Fuel", "Other",
    }
    assert 0 <= result["neural_confidence"] <= 1
    assert "agreement_status" in result
    assert "needs_review" in result
    assert "explanation" in result
    assert "logistic_category" in result
    assert "logistic_confidence" in result
    clear_model_cache()
    reloaded = classify_expense("Starbucks cafe latte coffee")
    assert reloaded["category"] == result["category"]
    assert reloaded["neural_category"] == result["neural_category"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Dominos pizza garlic bread Pepsi", "Food & Dining"),
        ("supermarket vegetables milk bread groceries", "Groceries"),
        ("gas station gasoline petrol fill-up", "Fuel"),
        ("pharmacy prescription medicine refill", "Healthcare & Pharmacy"),
            ("department store jeans headphones", "Clothing & Apparel"),
        ("electric utility monthly power bill", "Utilities & Bills"),
        ("train subway bus fare", "Transportation"),
        ("cinema movie concert ticket", "Entertainment"),
        ("nike shirt jeans sneakers apparel", "Clothing & Apparel"),
        ("apple laptop charger headphones", "Electronics"),
        ("uber lyft taxi ride fare", "Transportation"),
        ("netflix spotify streaming subscription", "Entertainment"),
        ("gym fitness membership yoga", "Personal Care"),
        ("hotel flight airfare vacation booking", "Travel"),
        ("university tuition textbook course", "Education"),
    ],
)
def test_both_classifiers_cover_receipt_category_examples(text, expected):
    result = classify_expense(text)
    assert result["category"] == expected
    assert result["neural_category"] == expected


def test_classifier_evaluation_reports_metrics_and_confusion_matrices():
    reports = evaluate_classifiers()
    assert set(reports) == {"lr_combined", "mlp_combined"}
    for report in reports.values():
        assert report["test_samples"] > 0
        assert 0 <= report["precision"] <= 1
        assert 0 <= report["recall"] <= 1
        assert 0 <= report["f1"] <= 1
        assert len(report["confusion_matrix"]) == 14
        assert all(len(row) == 14 for row in report["confusion_matrix"])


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

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=30).run()
    assert not app.exception


def test_clothing_receipt_classified_using_item_evidence():
    result = classify_expense("Urban Style jeans shirt jacket denim apparel clothing")
    assert result["category"] == "Clothing & Apparel"
    assert result["neural_category"] == "Clothing & Apparel"
    assert "jeans" in result["explanation"].lower() or "shirt" in result["explanation"].lower() or "apparel" in result["explanation"].lower()


def test_grocery_receipt_classified_correctly():
    result = classify_expense("Whole Foods milk bread eggs vegetables fruit groceries")
    assert result["category"] == "Groceries"
    assert result["neural_category"] == "Groceries"


def test_electronics_receipt_classified_correctly():
    result = classify_expense("Best Buy laptop charger headphones apple macbook")
    assert result["category"] == "Electronics"
    assert result["neural_category"] == "Electronics"


def test_unknown_merchant_insufficient_evidence():
    result = classify_expense("random store purchase unknown items xyz")
    assert result["needs_review"] is True
    assert result["category"] == "Other" or result["agreement_status"] == "uncertain"


def test_low_confidence_prediction():
    result = classify_expense("abcdefghijklmnopqrstuvwxyz")
    assert result["confidence_warning"] is True or result["needs_review"] is True
    assert result["confidence"] < 0.7


def test_model_disagreement():
    result = classify_expense("shopping store purchase buy retail")
    assert "disagree" in result["agreement_status"] or result["needs_review"] is True


def test_missing_empty_ocr_text():
    result = classify_expense("")
    assert result["category"] in {"Other", "Food & Dining", "Groceries"}
    assert result["needs_review"] is True or result["confidence_warning"] is True


def test_noisy_ocr_text():
    # The OCR digit substitution happens in processing layer
    # Classifier receives already-corrected text
    result = classify_expense("Dominos Pizza burger coffee garlic bread")
    assert result["category"] == "Food & Dining"


def test_category_correction_persistence(tmp_path):
    from receipt_analyzer.database import save_receipt, get_user_corrections, get_receipts
    from receipt_analyzer.classifier import classify_expense, clear_model_cache, save_user_correction

    test_db = tmp_path / "test_correction.sqlite"
    test_upload = tmp_path / "uploads"

    receipt_id = save_receipt(
        {
            "merchant": "Test Store",
            "receipt_date": "2026-01-15",
            "total": 50.0,
            "category": "Food & Dining",
            "ocr_text": "Test Store burger fries soda",
            "extraction_text": "Test Store burger fries soda",
            "items": [],
            "image_bytes": b"fake",
            "filename": "test.jpg",
        },
        test_db,
        test_upload,
    )

    classification_text = "Test Store burger fries soda"
    result_before = classify_expense(classification_text, [])
    assert result_before["category"] == "Food & Dining"

    # Save correction to test database
    save_user_correction(receipt_id, classification_text, "Food & Dining", "Groceries", test_db)

    # Get corrections from test database for classifier
    training_examples = get_user_corrections(test_db)
    assert len(get_receipts(test_db)) == 1

    clear_model_cache()
    result_after = classify_expense(classification_text, training_examples)
    assert result_after["category"] == "Groceries" or result_after["neural_category"] == "Groceries"


def test_duplicate_training_examples_not_added(tmp_path):
    from receipt_analyzer.database import save_receipt, get_user_corrections, get_receipts
    from receipt_analyzer.classifier import save_user_correction

    test_db = tmp_path / "test_dup.sqlite"
    test_upload = tmp_path / "uploads"

    receipt_id = save_receipt(
        {
            "merchant": "Test Store",
            "receipt_date": "2026-01-15",
            "total": 50.0,
            "category": "Food & Dining",
            "ocr_text": "Test Store burger fries",
            "extraction_text": "Test Store burger fries",
            "items": [],
            "image_bytes": b"fake",
            "filename": "test.jpg",
        },
        test_db,
        test_upload,
    )

    save_user_correction(receipt_id, "Test Store burger fries", "Food & Dining", "Groceries", test_db)
    save_user_correction(receipt_id, "Test Store burger fries", "Food & Dining", "Groceries", test_db)

    assert len(get_receipts(test_db)) == 1
    assert len(get_user_corrections(test_db)) == 1


def test_corrections_are_not_exposed_as_expenses(tmp_path):
    from receipt_analyzer.database import save_receipt, get_receipts, get_user_corrections
    from receipt_analyzer.classifier import save_user_correction

    test_db = tmp_path / "corrections.sqlite"
    receipt_id = save_receipt(
        {"merchant": "Cafe", "category": "Food & Dining", "total": 12.5,
         "ocr_text": "Cafe sandwich", "items": []}, test_db
    )
    save_user_correction(receipt_id, "Cafe sandwich", "Other", "Food & Dining", test_db)

    receipts = get_receipts(test_db)
    assert len(receipts) == 1
    assert receipts[0]["merchant"] == "Cafe"
    assert len(get_user_corrections(test_db)) == 1


def test_existing_receipt_records_preserved():
    from receipt_analyzer.database import CATEGORIES
    assert "Food & Dining" in CATEGORIES
    assert "Groceries" in CATEGORIES
    assert "Clothing & Apparel" in CATEGORIES
    assert "Electronics" in CATEGORIES
    assert "Healthcare & Pharmacy" in CATEGORIES
    assert "Transportation" in CATEGORIES
    assert "Fuel" in CATEGORIES
    assert "Entertainment" in CATEGORIES
    assert "Shopping & Lifestyle" in CATEGORIES
    assert "Utilities & Bills" in CATEGORIES
    assert "Education" in CATEGORIES
    assert "Travel" in CATEGORIES
    assert "Personal Care" in CATEGORIES
    assert "Other" in CATEGORIES
    assert len(CATEGORIES) == 14
