from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import cv2
import numpy as np
import pymupdf
import pytest

from receipt_analyzer.processing import analyze_receipt


def _pdf(*pages: str, encrypted: bool = False) -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_text((48, 60), text, fontsize=12)
    options = {}
    if encrypted:
        options = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "owner_pw": "owner", "user_pw": "secret"}
    value = document.tobytes(**options)
    document.close()
    return value


def test_text_pdf_extracts_embedded_text_without_ocr(monkeypatch):
    monkeypatch.setattr("receipt_analyzer.processing.run_ocr_details", lambda *_: pytest.fail("OCR should not run"))
    result = analyze_receipt(_pdf("CORNER CAFE\nCoffee 10.00\nTax 1.50\nTOTAL 11.50\nUSD"))
    assert result["source_type"] == "pdf"
    assert result["ocr_pages"] == 0 and result["page_count"] == 1
    assert result["total"] == 11.5 and result["currency"] == "USD"


def test_multipage_pdf_combines_receipt_text():
    result = analyze_receipt(_pdf("CORNER CAFE\nCoffee 10.00", "Tax 1.50\nTOTAL 11.50\nUSD"))
    assert result["page_count"] == 2
    assert "--- Page 1 ---" in result["ocr_text"] and "--- Page 2 ---" in result["extraction_text"]
    assert result["total"] == 11.5


def test_scanned_pdf_renders_pages_into_existing_ocr(monkeypatch):
    image = np.full((120, 180, 3), 255, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    document = pymupdf.open()
    page = document.new_page(width=180, height=120)
    page.insert_image(page.rect, stream=encoded.tobytes())
    blob = document.tobytes()
    document.close()
    seen = []

    def fake_ocr(image_bytes):
        seen.append(image_bytes)
        return ("SCAN SHOP\nTOTAL 24.00\nUSD", "SCAN SHOP\nTOTAL 24.00\nUSD", 0.91, [], [],
                {"width": 360, "height": 240, "brightness": 250, "contrast": 2, "sharpness": 4}, [])

    monkeypatch.setattr("receipt_analyzer.processing.run_ocr_details", fake_ocr)
    result = analyze_receipt(blob)
    assert len(seen) == 1 and seen[0].startswith(b"\x89PNG")
    assert result["ocr_pages"] == 1 and result["total"] == 24 and result["currency"] == "USD"


def test_synthetic_scanned_pdf_uses_local_easyocr_pipeline(
    tmp_path, synthetic_dominos_receipt_png
):
    image_path = tmp_path / "synthetic-dominos.png"
    image_path.write_bytes(synthetic_dominos_receipt_png)
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_image(page.rect, filename=str(image_path))
    blob = document.tobytes()
    document.close()
    result = analyze_receipt(blob)
    assert result["source_type"] == "pdf" and result["ocr_pages"] == 1
    assert result["total"] == 533.4


def test_invalid_and_encrypted_pdfs_are_rejected_safely():
    with pytest.raises(ValueError, match="readable PDF"):
        analyze_receipt(b"%PDF-invalid")
    with pytest.raises(ValueError, match="Encrypted PDFs"):
        analyze_receipt(_pdf("LOCKED RECEIPT", encrypted=True))


def test_existing_image_upload_path_is_unchanged():
    image = np.full((100, 80, 3), 255, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    result = analyze_receipt(encoded.tobytes())
    assert "source_type" not in result and result["ocr_text"] == ""


def test_streamlit_image_upload_review_save_and_history(tmp_path):
    project = Path(__file__).resolve().parents[1]
    image = np.full((120, 80, 3), 255, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    source = tmp_path / "blank-receipt.png"
    source.write_bytes(encoded.tobytes())
    db_path, uploads = tmp_path / "expenses.db", tmp_path / "uploads"
    env = os.environ.copy()
    env.update({"RECEIPT_DB_PATH": str(db_path), "RECEIPT_UPLOAD_DIR": str(uploads), "RECEIPT_DATA_DIR": str(tmp_path)})
    script = r"""
import sqlite3, sys
from pathlib import Path
from streamlit.testing.v1 import AppTest
project, source = Path(sys.argv[1]), Path(sys.argv[2])
app = AppTest.from_file(project / "app.py", default_timeout=90).run()
app.text_input[0].set_value("image-reviewer")
app.text_input[1].set_value("correct horse battery staple")
app.text_input[2].set_value("correct horse battery staple")
next(b for b in app.button if b.label == "Create account").click().run()
assert not app.exception, [e.message for e in app.exception]
app.radio[0].set_value("Upload Receipts").run()
app.file_uploader[0].set_value((source.name, source.read_bytes(), "image/png")).run()
next(b for b in app.button if b.label == "Process receipts with OCR").click().run(timeout=90)
assert not app.exception, [e.message for e in app.exception]
next(b for b in app.button if b.label == "Save reviewed receipt").click().run()
assert not app.exception, [e.message for e in app.exception]
app.radio[0].set_value("Receipt History").run()
assert not app.exception, [e.message for e in app.exception]
conn = sqlite3.connect(__import__("os").environ["RECEIPT_DB_PATH"])
row = conn.execute("SELECT filename,image_path FROM receipts").fetchone()
assert row[0] == source.name and row[1].endswith(".png")
assert Path(row[1]).read_bytes() == source.read_bytes()
print("IMAGE_UPLOAD_SAVE_HISTORY_OK")
"""
    completed = subprocess.run([sys.executable, "-c", script, str(project), str(source)], cwd=project, env=env,
                               capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    assert "IMAGE_UPLOAD_SAVE_HISTORY_OK" in completed.stdout
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM receipts").fetchone()[0] == 1


def test_streamlit_pdf_upload_review_save_and_history(tmp_path):
    project = Path(__file__).resolve().parents[1]
    source = tmp_path / "selectable.pdf"
    source.write_bytes(_pdf("CORNER CAFE\nCoffee 10.00\nTax 1.50\nTOTAL 11.50\nUSD"))
    db_path = tmp_path / "expenses.db"
    uploads = tmp_path / "uploads"
    env = os.environ.copy()
    env.update({"RECEIPT_DB_PATH": str(db_path), "RECEIPT_UPLOAD_DIR": str(uploads), "RECEIPT_DATA_DIR": str(tmp_path)})
    script = r"""
import sqlite3, sys
from pathlib import Path
from streamlit.testing.v1 import AppTest
project, source = Path(sys.argv[1]), Path(sys.argv[2])
app = AppTest.from_file(project / "app.py", default_timeout=90).run()
assert not app.exception, [e.message for e in app.exception]
app.text_input[0].set_value("pdf-reviewer")
app.text_input[1].set_value("correct horse battery staple")
app.text_input[2].set_value("correct horse battery staple")
next(b for b in app.button if b.label == "Create account").click().run()
assert not app.exception, [e.message for e in app.exception]
app.radio[0].set_value("Upload Receipts").run()
app.file_uploader[0].set_value((source.name, source.read_bytes(), "application/pdf")).run()
next(b for b in app.button if b.label == "Process receipts with OCR").click().run(timeout=90)
assert not app.exception, [e.message for e in app.exception]
next(b for b in app.button if b.label == "Save reviewed receipt").click().run()
assert not app.exception, [e.message for e in app.exception]
app.radio[0].set_value("Receipt History").run()
assert not app.exception, [e.message for e in app.exception]
db = sqlite3.connect(__import__("os").environ["RECEIPT_DB_PATH"])
row = db.execute("SELECT filename,image_path,total,category FROM receipts").fetchone()
assert row[0] == source.name and row[1].endswith(".pdf") and row[2] == 11.5 and row[3], row
assert Path(row[1]).read_bytes() == source.read_bytes()
print("PDF_UPLOAD_SAVE_HISTORY_OK")
"""
    completed = subprocess.run([sys.executable, "-c", script, str(project), str(source)], cwd=project, env=env,
                               capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    assert "PDF_UPLOAD_SAVE_HISTORY_OK" in completed.stdout
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM receipts").fetchone()[0] == 1
