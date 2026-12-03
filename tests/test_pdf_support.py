from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from receipt_analyzer.processing import analyze_receipt


def _pdf_with_text(*pages: str, encryption: bool = False) -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_text((48, 60), text, fontsize=12)
    options = {}
    if encryption:
        options = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "owner_pw": "owner", "user_pw": "secret"}
    result = document.tobytes(**options)
    document.close()
    return result


def test_text_pdf_extracts_embedded_text_without_ocr(monkeypatch):
    monkeypatch.setattr("receipt_analyzer.processing.run_ocr_details", lambda *_: pytest.fail("OCR should not run for selectable PDF text"))
    result = analyze_receipt(_pdf_with_text("CORNER CAFE\nCoffee 10.00\nTax 1.50\nTOTAL 11.50\nUSD"))
    assert result["source_type"] == "pdf"
    assert result["page_count"] == 1
    assert result["ocr_pages"] == 0
    assert "CORNER CAFE" in result["ocr_text"]
    assert result["total"] == 11.5


def test_multipage_pdf_combines_text_and_keeps_page_markers():
    result = analyze_receipt(_pdf_with_text("CORNER CAFE\nCoffee 10.00", "Tax 1.50\nTOTAL 11.50\nUSD"))
    assert result["page_count"] == 2
    assert "--- Page 1 ---" in result["ocr_text"]
    assert "--- Page 2 ---" in result["extraction_text"]
    assert result["total"] == 11.5


def test_scanned_pdf_renders_page_and_uses_existing_ocr(monkeypatch):
    image = np.full((180, 300, 3), 255, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    document = pymupdf.open()
    page = document.new_page(width=300, height=180)
    page.insert_image(page.rect, stream=encoded.tobytes())
    pdf_bytes = document.tobytes()
    document.close()
    called = []
    def fake_ocr(page_bytes):
        called.append(page_bytes)
        return ("SCAN SHOP\nTOTAL 24.00", "SCAN SHOP\nTOTAL 24.00", 0.91, [], [],
                {"width": 600.0, "height": 360.0, "brightness": 250.0, "contrast": 2.0, "sharpness": 4.0}, [])
    monkeypatch.setattr("receipt_analyzer.processing.run_ocr_details", fake_ocr)
    result = analyze_receipt(pdf_bytes)
    assert len(called) == 1 and called[0].startswith(b"\x89PNG")
    assert result["ocr_pages"] == 1
    assert "SCAN SHOP" in result["ocr_text"]
    assert result["total"] == 24.0


def test_scanned_pdf_uses_existing_ocr_pipeline(
    tmp_path, synthetic_dominos_receipt_png
):
    image_path = tmp_path / "synthetic-dominos.png"
    image_path.write_bytes(synthetic_dominos_receipt_png)
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_image(page.rect, filename=str(image_path))
    pdf_bytes = document.tobytes()
    document.close()
    result = analyze_receipt(pdf_bytes)
    assert result["source_type"] == "pdf" and result["ocr_pages"] == 1
    assert result["total"] == 533.4


def test_invalid_and_encrypted_pdfs_are_rejected_safely():
    with pytest.raises(ValueError, match="readable PDF"):
        analyze_receipt(b"%PDF-not a valid document")
    with pytest.raises(ValueError, match="Encrypted PDFs"):
        analyze_receipt(_pdf_with_text("SECRET RECEIPT", encryption=True))


def test_image_upload_path_remains_supported():
    image = np.full((120, 80, 3), 255, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    result = analyze_receipt(encoded.tobytes())
    assert "source_type" not in result
    assert result["ocr_text"] == ""


def test_streamlit_pdf_upload_to_save_preserves_original(tmp_path):
    project = Path(__file__).resolve().parents[1]
    pdf_path = tmp_path / "native-receipt.pdf"
    pdf_path.write_bytes(_pdf_with_text("CORNER CAFE\nCoffee 10.00\nTax 1.50\nTOTAL 11.50\nUSD"))
    db_path, upload_dir = tmp_path / "expenses.db", tmp_path / "uploads"
    env = os.environ.copy()
    env.update({"RECEIPT_DB_PATH": str(db_path), "RECEIPT_UPLOAD_DIR": str(upload_dir), "RECEIPT_DATA_DIR": str(tmp_path)})
    script = r"""
import sqlite3, sys
from pathlib import Path
from streamlit.testing.v1 import AppTest
project, pdf_path = Path(sys.argv[1]), Path(sys.argv[2])
app = AppTest.from_file(str(project / "app.py"), default_timeout=90).run()
assert not app.exception, [item.message for item in app.exception]
app.text_input[0].set_value("pdf-reviewer")
app.text_input[1].set_value("correct horse battery staple")
app.text_input[2].set_value("correct horse battery staple")
next(button for button in app.button if button.label == "Create account").click().run()
assert not app.exception, [item.message for item in app.exception]
app.radio[0].set_value("Upload Receipts").run()
app.file_uploader[0].set_value((pdf_path.name, pdf_path.read_bytes(), "application/pdf")).run()
next(button for button in app.button if button.label == "Process receipts with OCR").click().run(timeout=90)
assert not app.exception, [item.message for item in app.exception]
next(button for button in app.button if button.label == "Save reviewed receipt").click().run()
assert not app.exception, [item.message for item in app.exception]
app.radio[0].set_value("Receipt History").run()
assert not app.exception, [item.message for item in app.exception]
conn = sqlite3.connect(__import__("os").environ["RECEIPT_DB_PATH"])
row = conn.execute("SELECT filename,image_path,total,category FROM receipts").fetchone()
assert row[0] == pdf_path.name and row[1].endswith(".pdf") and row[2] == 11.5 and row[3], row
assert Path(row[1]).read_bytes() == pdf_path.read_bytes()
print("PDF_UPLOAD_SAVE_OK")
"""
    completed = subprocess.run([sys.executable, "-c", script, str(project), str(pdf_path)], cwd=project, env=env, capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    assert "PDF_UPLOAD_SAVE_OK" in completed.stdout
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM receipts").fetchone()[0] == 1
