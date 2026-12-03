"""Small, explainable monthly spending estimates from recorded receipts."""
from __future__ import annotations

from collections import defaultdict
from datetime import date
import math
from statistics import mean, pstdev
from typing import Any


def monthly_forecast(receipts: list[dict[str, Any]], as_of: date | None = None, min_months: int = 3) -> dict[str, Any]:
    """Forecast next month by currency using the mean of the last 3 complete months.

    Returns no forecast unless each currency has at least ``min_months`` distinct
    non-empty historical months. Estimates and a one-standard-deviation range are
    descriptive only; they are not a predictive interval.
    """
    today = as_of or date.today()
    first_this_month = today.replace(day=1)
    # Use complete months only, avoiding an incomplete current-month extrapolation.
    grouped: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in receipts:
        if row.get("total") is None or not row.get("receipt_date"):
            continue
        try:
            day = date.fromisoformat(str(row["receipt_date"])[:10])
            amount = float(row["total"])
        except (ValueError, TypeError):
            continue
        if not math.isfinite(amount):
            continue
        if day < first_this_month:
            grouped[str(row.get("currency") or "Not detected")][day.strftime("%Y-%m")] += amount
    output = []
    for currency, months in grouped.items():
        recent = sorted(months.items())[-3:]
        if len(recent) < min_months:
            continue
        values = [v for _, v in recent]
        avg = mean(values)
        spread = pstdev(values)
        output.append({
            "currency": currency,
            "forecast": avg,
            "lower": max(0.0, avg - spread),
            "upper": avg + spread,
            "months_used": [m for m, _ in recent],
            "method": "mean of the last three complete months; range is mean ± population standard deviation",
        })
    return {
        "target_month": first_this_month.strftime("%Y-%m"),
        "forecasts": sorted(output, key=lambda x: x["currency"]),
        "insufficient_history": not bool(output),
        "limitation": "Descriptive estimate from recorded receipts only; missing receipts, seasonality, and irregular expenses are not modeled. The range is not a confidence interval.",
    }
