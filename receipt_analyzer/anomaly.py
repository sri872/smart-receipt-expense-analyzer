"""Currency-separated, review-only expense anomaly indicators."""
from __future__ import annotations

from collections import Counter
from datetime import date
import math
from statistics import median
from typing import Any

from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction import DictVectorizer


MIN_ANOMALY_HISTORY = 20


def detect_expense_anomalies(
    receipts: list[dict[str, Any]],
    *,
    min_history: int = MIN_ANOMALY_HISTORY,
    contamination: float = 0.05,
) -> dict[str, Any]:
    """Return review indicators per currency; this is not fraud classification."""
    if not 0 < contamination <= 0.2:
        raise ValueError("contamination must be between 0 and 0.2")
    currencies: dict[str, list[dict[str, Any]]] = {}
    for row in receipts:
        try:
            amount = float(row.get("total"))
            when = date.fromisoformat(str(row.get("receipt_date") or "")[:10])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(amount) or amount <= 0:
            continue
        item = {**row, "_amount": amount, "_date": when}
        currencies.setdefault(str(row.get("currency") or "Unknown"), []).append(item)

    findings: list[dict[str, Any]] = []
    insufficient: list[str] = []
    for currency, rows in sorted(currencies.items()):
        if len(rows) < min_history:
            insufficient.append(currency)
            continue
        merchant_month = Counter(
            (str(row.get("merchant") or "Unknown").strip().casefold(), row["_date"].strftime("%Y-%m"))
            for row in rows
        )
        category_month: Counter[tuple[str, str]] = Counter()
        for row in rows:
            category_month[(str(row.get("category") or "Other"), row["_date"].strftime("%Y-%m"))] += row["_amount"]
        vectors = []
        for row in rows:
            merchant = str(row.get("merchant") or "Unknown").strip().casefold()
            month = row["_date"].strftime("%Y-%m")
            category = str(row.get("category") or "Other")
            vectors.append({
                "log_amount": math.log1p(row["_amount"]),
                "weekday": row["_date"].weekday() / 6,
                "merchant_month_count": math.log1p(merchant_month[(merchant, month)]),
                "category_month_spend": math.log1p(category_month[(category, month)]),
                f"category={category}": 1.0,
                f"merchant={merchant}": 1.0,
            })
        matrix = DictVectorizer(sparse=True).fit_transform(vectors)
        model = IsolationForest(
            n_estimators=100,
            contamination=min(contamination, max(1 / len(rows), contamination)),
            random_state=42,
            n_jobs=1,
        ).fit(matrix)
        labels = model.predict(matrix)
        scores = model.decision_function(matrix)
        amount_median = median(row["_amount"] for row in rows)
        amount_mad = median(abs(row["_amount"] - amount_median) for row in rows)
        merchant_month_values: dict[tuple[str, str], int] = dict(merchant_month)
        merchant_counts: dict[str, list[int]] = {}
        for (merchant, _month), count in merchant_month_values.items():
            merchant_counts.setdefault(merchant, []).append(count)
        for row, label, score in zip(rows, labels, scores):
            if label == -1:
                merchant = str(row.get("merchant") or "Unknown").strip().casefold()
                month = row["_date"].strftime("%Y-%m")
                category = str(row.get("category") or "Other")
                amount_limit = amount_median + max(3 * amount_mad, amount_median)
                reasons = []
                if row["_amount"] > amount_limit:
                    reasons.append("Transaction amount is high relative to this currency's history.")
                own_counts = merchant_counts.get(merchant, [])
                usual_count = median(own_counts) if own_counts else 0
                count_this_month = merchant_month[(merchant, month)]
                if count_this_month >= 4 and count_this_month > max(usual_count * 3, 3):
                    reasons.append("Transaction frequency at this merchant is unusually high this month.")
                if not reasons:
                    reasons.append("Isolation Forest found unusual amount, timing, merchant, or category context.")
                findings.append({
                    "receipt_id": row.get("id"),
                    "merchant": row.get("merchant") or "Not detected",
                    "receipt_date": row["_date"].isoformat(),
                    "category": row.get("category") or "Other",
                    "currency": currency,
                    "amount": row["_amount"],
                    "score": float(score),
                    "label": "Suspicious indicator",
                    "reason": " ".join(reasons),
                })
    return {
        "findings": sorted(findings, key=lambda item: item["score"]),
        "currencies_analyzed": sorted(set(currencies) - set(insufficient)),
        "insufficient_currencies": insufficient,
        "minimum_history": min_history,
        "interpretation": "Indicators identify unusual records for review; they do not establish fraud or error.",
    }
