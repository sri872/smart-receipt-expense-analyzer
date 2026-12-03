from __future__ import annotations

from decimal import Decimal, InvalidOperation
from statistics import median
from typing import Any

from .analytics import unique_receipts
from .database import category_equivalents


def _decimal(value: Any) -> Decimal | None:
    if value is None:
        return None
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return amount if amount.is_finite() and amount >= 0 else None


def budget_status(
    budgets: list[dict[str, Any]],
    receipts: list[dict[str, Any]],
    month: str | None = None,
) -> list[dict[str, Any]]:
    """Return category budgets with month/currency-matched recorded spending."""
    usage: dict[tuple[str, str, str], Decimal] = {}
    for row in unique_receipts(receipts):
        receipt_date = str(row.get("receipt_date") or "")
        amount = _decimal(row.get("total"))
        currency = str(row.get("currency") or "").upper()
        category = str(row.get("category") or "Other")
        if amount is None or len(receipt_date) < 7 or not currency:
            continue
        key = (receipt_date[:7], currency, category)
        usage[key] = usage.get(key, Decimal("0")) + amount

    results = []
    for budget in budgets:
        budget_month = str(budget.get("month") or "")
        if month and budget_month != month:
            continue
        amount = _decimal(budget.get("amount"))
        if amount is None or amount <= 0:
            continue
        currency = str(budget.get("currency") or "").upper()
        category = str(budget.get("category") or "Other")
        spent = sum(
            (
                usage.get((budget_month, currency, equivalent), Decimal("0"))
                for equivalent in category_equivalents(category)
            ),
            Decimal("0"),
        )
        results.append({
            **budget,
            "spent": spent,
            "remaining": amount - spent,
            "utilization": spent / amount,
            "over_budget": spent > amount,
        })
    return results


def unusual_expenses(
    receipts: list[dict[str, Any]], multiplier: Decimal = Decimal("3")
) -> list[dict[str, Any]]:
    """Flag recorded totals well above the same-currency median when sample size permits."""
    by_currency: dict[str, list[Decimal]] = {}
    for receipt in unique_receipts(receipts):
        amount = _decimal(receipt.get("total"))
        currency = str(receipt.get("currency") or "").upper()
        if amount is not None and amount > 0 and currency:
            by_currency.setdefault(currency, []).append(amount)

    baselines = {
        currency: median(amounts)
        for currency, amounts in by_currency.items()
        if len(amounts) >= 3
    }
    results = []
    for receipt in unique_receipts(receipts):
        amount = _decimal(receipt.get("total"))
        currency = str(receipt.get("currency") or "").upper()
        baseline = baselines.get(currency)
        if amount is None or baseline is None or baseline <= 0:
            continue
        if amount > baseline * multiplier:
            results.append({
                **receipt,
                "baseline_median": baseline,
                "multiple_of_median": amount / baseline,
            })
    return results
