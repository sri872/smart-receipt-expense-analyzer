from __future__ import annotations

from typing import Any


def budget_status(budgets: list[dict[str, Any]], receipts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Calculate currency- and month-isolated spend against each budget."""
    results = []
    for budget in budgets:
        spent = sum(float(row["total"]) for row in receipts
                    if row.get("total") is not None
                    and str(row.get("receipt_date") or "")[:7] == budget["month"]
                    and (row.get("currency") or "Not detected") == budget["currency"]
                    and (budget["category"] == "All categories" or row.get("category") == budget["category"]))
        remaining = float(budget["amount"]) - spent
        results.append({**budget, "spent": spent, "remaining": remaining,
                        "overspent": max(0.0, -remaining),
                        "status": "Over budget" if remaining < 0 else "Within budget"})
    return results
