from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any


def _money(value: Any) -> Decimal:
    try:
        amount = Decimal(str(value))
        return amount if amount.is_finite() else Decimal(0)
    except (InvalidOperation, TypeError, ValueError):
        return Decimal(0)


def budget_status(budgets: list[dict[str, Any]], receipts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Calculate currency- and month-isolated spend against each budget."""
    results = []
    for budget in budgets:
        spent_amount = sum((_money(row.get("total")) for row in receipts
                            if row.get("total") is not None
                            and str(row.get("receipt_date") or "")[:7] == budget["month"]
                            and (row.get("currency") or "Not detected") == budget["currency"]
                            and (budget["category"] == "All categories" or row.get("category") == budget["category"])),
                           Decimal(0))
        remaining_amount = _money(budget["amount"]) - spent_amount
        results.append({**budget, "spent": float(spent_amount), "remaining": float(remaining_amount),
                        "overspent": float(max(Decimal(0), -remaining_amount)),
                        "status": "Over budget" if remaining_amount < 0 else "Within budget"})
    return results
