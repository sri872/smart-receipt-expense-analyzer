from __future__ import annotations

import json
import os
import stat
from datetime import date, timedelta
from pathlib import Path

import pytest

from receipt_analyzer import backups, exchange_rates
from receipt_analyzer.budgets import budget_status
from receipt_analyzer.database import delete_budget, get_budgets, save_budget
from receipt_analyzer.forecast import monthly_forecast


def test_budget_crud_and_unique_upsert(tmp_path):
    db = tmp_path / "budgets.db"
    budget_id = save_budget("2026-01", "Food & Dining", "USD", 200, db_path=db)
    assert save_budget("2026-01", "Food & Dining", "USD", 250, db_path=db) == budget_id
    assert get_budgets(db)[0]["amount"] == 250
    with pytest.raises(ValueError):
        save_budget("2026-13", "Food & Dining", "USD", 20, db_path=db)
    delete_budget(budget_id, db)
    assert get_budgets(db) == []


def test_budget_status_tracks_currency_month_and_category_separately():
    budgets = [{"id": 1, "month": "2026-01", "category": "Food & Dining", "currency": "USD", "amount": 100}]
    receipts = [
        {"receipt_date": "2026-01-05", "category": "Food & Dining", "currency": "USD", "total": 120},
        {"receipt_date": "2026-01-06", "category": "Groceries", "currency": "USD", "total": 50},
        {"receipt_date": "2026-01-07", "category": "Food & Dining", "currency": "EUR", "total": 70},
        {"receipt_date": "2026-02-07", "category": "Food & Dining", "currency": "USD", "total": 90},
    ]
    result = budget_status(budgets, receipts)[0]
    assert result["spent"] == 120
    assert result["remaining"] == -20
    assert result["overspent"] == 20
    assert result["status"] == "Over budget"


def test_forecast_requires_three_complete_months_and_separates_currency():
    rows = []
    for month, amount in ((1, 100), (2, 200), (3, 300)):
        rows.append({"receipt_date": f"2026-{month:02d}-10", "total": amount, "currency": "USD"})
    rows.append({"receipt_date": "2026-04-02", "total": 999, "currency": "USD"})
    result = monthly_forecast(rows, as_of=date(2026, 4, 15))
    assert result["target_month"] == "2026-04"
    assert result["forecasts"][0]["forecast"] == 200
    assert result["forecasts"][0]["months_used"] == ["2026-01", "2026-02", "2026-03"]
    assert monthly_forecast(rows[:2], as_of=date(2026, 4, 15))["insufficient_history"]


def test_exchange_rate_online_cache_and_stale_offline(monkeypatch, tmp_path):
    db = tmp_path / "rates.db"

    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return None
        def read(self): return json.dumps({"date": "2026-01-02", "rate": 0.92}).encode()

    monkeypatch.setattr(exchange_rates, "urlopen", lambda *a, **k: Response())
    online = exchange_rates.get_exchange_rate("USD", "EUR", db_path=db)
    assert online["rate"] == 0.92 and not online["cached"]
    cached = exchange_rates.get_exchange_rate("USD", "EUR", db_path=db)
    assert cached["cached"] and not cached["stale"]
    monkeypatch.setattr(exchange_rates, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    stale = exchange_rates.get_exchange_rate("USD", "EUR", db_path=db, max_age=timedelta(0))
    assert stale["rate"] == 0.92 and stale["stale"]
    missing = exchange_rates.get_exchange_rate("GBP", "JPY", db_path=db)
    assert missing["rate"] is None and "error" in missing


def test_backup_checksums_preview_and_restore_on_separate_copy(monkeypatch, tmp_path):
    live_data = tmp_path / "live-data"
    live_db = live_data / "expenses.db"
    live_uploads = live_data / "uploads"
    live_models = live_data / "models"
    live_data.mkdir()
    monkeypatch.setattr(backups, "DATABASE_PATH", live_db)
    monkeypatch.setattr(backups, "DATA_DIR", live_data)
    monkeypatch.setattr(backups, "UPLOAD_DIR", live_uploads)
    monkeypatch.setattr(backups, "MODEL_PATH", live_models / "active.joblib")

    from receipt_analyzer.database import initialize_database, save_receipt, get_receipts
    initialize_database(live_db)
    save_receipt({"merchant": "Before", "receipt_date": "2026-01-01", "total": 12,
                  "currency": "USD", "category": "Food & Dining", "ocr_text": "meal", "items": []}, live_db, live_uploads)
    live_uploads.mkdir()
    (live_uploads / "scan.png").write_bytes(b"image bytes")
    live_models.mkdir()
    (live_models / "active.joblib").write_bytes(b"model bytes")

    archive = backups.create_backup_bytes()
    preview = backups.inspect_backup_bytes(archive)
    assert preview["database_counts"]["receipts"] == 1
    assert preview["image_count"] == 1 and preview["model_count"] == 1
    corrupted = bytearray(archive)
    corrupted[-30] ^= 0x01
    with pytest.raises(ValueError):
        backups.inspect_backup_bytes(bytes(corrupted))

    save_receipt({"merchant": "After", "category": "Other", "ocr_text": "other", "items": []}, live_db, live_uploads)
    (live_uploads / "extra.png").write_bytes(b"extra")
    result = backups.restore_backup_bytes(archive)
    assert [row["merchant"] for row in get_receipts(live_db)] == ["Before"]
    assert (live_uploads / "scan.png").read_bytes() == b"image bytes"
    assert not (live_uploads / "extra.png").exists()
    assert (live_models / "active.joblib").read_bytes() == b"model bytes"
    assert (tmp_path / "live-data" / "expenses.db").is_file()
    safety = result["safety_copy"]
    assert (tmp_path / "live-data" / "expenses.db").is_file()
    assert (tmp_path / "live-data").is_dir()
    assert Path(safety).is_dir()
    if os.name == "posix":
        assert stat.S_IMODE(live_db.stat().st_mode) & 0o077 == 0
        assert stat.S_IMODE((live_uploads / "scan.png").stat().st_mode) & 0o077 == 0


def test_streamlit_navigation_covers_new_and_existing_pages():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=60).run()
    assert not app.exception
    if not app.radio:
        fields = {widget.label: widget for widget in app.text_input}
        fields["Username"].set_value("demo-owner")
        fields["Password"].set_value("correct horse battery staple")
        if "Confirm password" in fields:
            fields["Confirm password"].set_value("correct horse battery staple")
            button_label = "Create account"
        else:
            button_label = "Sign in"
        next(button for button in app.button if button.label == button_label).click().run()
        assert not app.exception
        if not app.radio:
            app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=60).run()
    assert app.radio, "Successful local login should expose application navigation."
    for page in ("Upload Receipts", "Receipt History", "Analytics", "Budgets", "AI Expense Assistant", "Anomaly Indicators", "Product Prices", "Settings"):
        app.radio[0].set_value(page).run()
        assert not app.exception, f"Streamlit page raised an exception: {page}"


def test_expanded_ml_comparison_uses_validation_and_reports_untouched_test():
    from receipt_analyzer.ml_evaluation import evaluate_model_suite

    result = evaluate_model_suite()
    families = {row["family"] for row in result["validation_candidates"]}
    feature_sets = {row["features"] for row in result["validation_candidates"]}
    assert families == {"MLP", "Logistic Regression", "Linear SVM", "ComplementNB"}
    assert feature_sets == {"word", "char", "combined"}
    assert len(result["validation_candidates"]) == 30
    assert result["split"]["test_used_for_selection"] is False
    assert result["test"]["samples"] == 151
    assert 0 <= result["test"]["macro_f1"] <= 1
    assert len(result["test"]["confusion_matrix"]) == 14
