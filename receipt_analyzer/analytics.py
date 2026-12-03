from __future__ import annotations

import hashlib
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


_FREQUENCIES = {"daily", "weekly", "monthly", "yearly", "all"}


def _image_hash(record: dict[str, Any]) -> str | None:
    digest = record.get("image_sha256")
    if digest:
        return str(digest).lower()
    image_path = record.get("image_path")
    if not image_path:
        return None
    try:
        return hashlib.sha256(Path(str(image_path)).read_bytes()).hexdigest()
    except OSError:
        return None


def unique_receipts(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep all receipts except exact-image duplicates, retaining their saved rows."""
    unique: list[dict[str, Any]] = []
    seen_images: set[str] = set()
    for record in records:
        image_hash = _image_hash(record)
        if image_hash is not None:
            if image_hash in seen_images:
                continue
            seen_images.add(image_hash)
        unique.append(record)
    return unique


def _receipt_date(record: dict[str, Any]) -> date | None:
    value = record.get("receipt_date")
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def filter_receipts(
    records: list[dict[str, Any]],
    start_date: date | None = None,
    end_date: date | None = None,
) -> list[dict[str, Any]]:
    if start_date and end_date and start_date > end_date:
        raise ValueError("The start date must not be after the end date.")
    filtered: list[dict[str, Any]] = []
    for record in unique_receipts(records):
        transaction_date = _receipt_date(record)
        if start_date or end_date:
            if transaction_date is None:
                continue
            if start_date and transaction_date < start_date:
                continue
            if end_date and transaction_date > end_date:
                continue
        filtered.append(record)
    return filtered


def _amount(record: dict[str, Any]) -> Decimal | None:
    value = record.get("total")
    if value is None:
        return None
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return amount if amount.is_finite() else None


def _period_key(transaction_date: date, frequency: str) -> str:
    if frequency == "daily":
        return transaction_date.isoformat()
    if frequency == "weekly":
        week_start = transaction_date - timedelta(days=transaction_date.weekday())
        week_end = week_start + timedelta(days=6)
        return f"{week_start.isoformat()}/{week_end.isoformat()}"
    if frequency == "monthly":
        return transaction_date.strftime("%Y-%m")
    if frequency == "yearly":
        return str(transaction_date.year)
    return "All time"


def aggregate_spending(
    records: list[dict[str, Any]],
    frequency: str,
    start_date: date | None = None,
    end_date: date | None = None,
) -> list[dict[str, Any]]:
    """Aggregate unique saved receipt totals by period and currency."""
    if frequency not in _FREQUENCIES:
        raise ValueError(f"Unsupported spending frequency: {frequency}")
    selected = filter_receipts(records, start_date, end_date)
    totals: dict[tuple[str, str], Decimal] = {}
    counts: dict[tuple[str, str], int] = {}
    for record in selected:
        amount = _amount(record)
        if amount is None:
            continue
        transaction_date = _receipt_date(record)
        if frequency != "all" and transaction_date is None:
            continue
        period = _period_key(transaction_date, frequency) if transaction_date else "All time"
        currency = str(record.get("currency") or "Not detected").strip() or "Not detected"
        key = (period, currency)
        totals[key] = totals.get(key, Decimal("0")) + amount
        counts[key] = counts.get(key, 0) + 1
    return [
        {
            "period": period,
            "currency": currency,
            "total": totals[(period, currency)],
            "receipts": counts[(period, currency)],
        }
        for period, currency in sorted(totals)
    ]


def monthly_category_growth(
    records: list[dict[str, Any]], reference_date: date | None = None
) -> list[dict[str, Any]]:
    """Compare actual current- and prior-month category spending per currency."""
    current_date = reference_date or date.today()
    current_month = current_date.strftime("%Y-%m")
    previous_month_date = current_date.replace(day=1) - timedelta(days=1)
    previous_month = previous_month_date.strftime("%Y-%m")
    amounts: dict[tuple[str, str, str], Decimal] = {}
    for record in unique_receipts(records):
        amount = _amount(record)
        transaction_date = _receipt_date(record)
        if amount is None or transaction_date is None:
            continue
        month = transaction_date.strftime("%Y-%m")
        if month not in {current_month, previous_month}:
            continue
        currency = str(record.get("currency") or "Not detected").strip() or "Not detected"
        category = str(record.get("category") or "Other")
        key = (currency, category, month)
        amounts[key] = amounts.get(key, Decimal("0")) + amount

    categories = {(currency, category) for currency, category, _ in amounts}
    rows = []
    for currency, category in sorted(categories):
        previous = amounts.get((currency, category, previous_month), Decimal("0"))
        current = amounts.get((currency, category, current_month), Decimal("0"))
        change = current - previous
        rows.append(
            {
                "currency": currency,
                "category": category,
                "previous_month": previous_month,
                "previous_spending": previous,
                "current_month": current_month,
                "current_spending": current,
                "change": change,
                "change_percent": (
                    change / previous * Decimal("100") if previous else None
                ),
            }
        )
    return rows


def forecast_monthly_spending(
    records: list[dict[str, Any]],
    reference_date: date | None = None,
    history_months: int = 3,
) -> dict[str, Any]:
    """Estimate a full month from the immediately preceding complete months."""
    if history_months < 2:
        raise ValueError("A forecast requires at least two completed history months.")
    current_date = reference_date or date.today()
    first_current = current_date.replace(day=1)
    month_starts = []
    cursor = first_current
    for _ in range(history_months):
        cursor = cursor - timedelta(days=1)
        cursor = cursor.replace(day=1)
        month_starts.append(cursor)
    month_starts.reverse()
    month_labels = [month.strftime("%Y-%m") for month in month_starts]
    totals = {
        (row["period"], row["currency"]): row["total"]
        for row in aggregate_spending(records, "monthly")
    }
    currencies = sorted({currency for _, currency in totals})
    forecasts = []
    insufficient = []
    for currency in currencies:
        monthly_values = [totals.get((month, currency)) for month in month_labels]
        if any(value is None for value in monthly_values):
            insufficient.append(currency)
            continue
        forecast = sum(monthly_values, Decimal("0")) / Decimal(history_months)
        forecasts.append(
            {
                "currency": currency,
                "forecast": forecast,
                "history_months": month_labels,
                "history_total": sum(monthly_values, Decimal("0")),
            }
        )
    return {
        "target_month": first_current.strftime("%Y-%m"),
        "history_months": month_labels,
        "forecasts": forecasts,
        "insufficient_currencies": insufficient,
    }
