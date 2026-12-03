"""Conservative product price comparisons requiring a recognized package size."""
from __future__ import annotations

from collections import defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
import re
from typing import Any


_SIZE = re.compile(
    r"(?P<amount>\d+(?:\.\d+)?)\s*(?P<unit>fl\s*oz|kg|g|mg|lb|lbs|oz|l|ml|cl|ct|count|pack)\b",
    re.IGNORECASE,
)
_MULTIPACK = re.compile(r"(?P<count>\d+)\s*[x×]\s*(?P<amount>\d+(?:\.\d+)?)\s*(?P<unit>fl\s*oz|kg|g|mg|lb|lbs|oz|l|ml|cl)\b", re.I)
_UNIT_TO_BASE = {
    "kg": ("mass_g", 1000), "g": ("mass_g", 1), "mg": ("mass_g", 0.001),
    "lb": ("mass_g", 453.59237), "lbs": ("mass_g", 453.59237), "oz": ("mass_g", 28.349523125),
    "fl oz": ("volume_ml", 29.5735295625), "floz": ("volume_ml", 29.5735295625),
    "l": ("volume_ml", 1000), "ml": ("volume_ml", 1), "cl": ("volume_ml", 10),
    "ct": ("count", 1), "count": ("count", 1), "pack": ("pack", 1),
}


def normalize_product(description: str) -> dict[str, Any] | None:
    """Normalize an item while preserving recognized package size for safe grouping."""
    text = str(description or "").casefold().replace("×", "x")
    match = _MULTIPACK.search(text)
    count = 1
    size_match: re.Match[str] | None = match
    if match:
        count = int(match.group("count"))
    else:
        size_match = _SIZE.search(text)
    if not size_match:
        return None
    unit = re.sub(r"\s+", " ", size_match.group("unit").casefold()).strip()
    dimension, multiplier = _UNIT_TO_BASE.get(unit, ("count", 1))
    amount = Decimal(size_match.group("amount")) * Decimal(str(multiplier)) * count
    if amount <= 0:
        return None
    amount = amount.quantize(Decimal("0.001"))
    product_name = text[:size_match.start()] + " " + text[size_match.end():]
    product_name = re.sub(r"\b(?:of|x|pack|size)\b", " ", product_name)
    product_name = re.sub(r"[^a-z0-9]+", " ", product_name)
    product_name = " ".join(product_name.split())
    if len(product_name) < 2:
        return None
    return {
        "name": product_name,
        "size_dimension": dimension,
        "size_base_amount": float(amount.normalize()),
        "size_display": f"{float(amount.normalize()):g} {dimension}",
    }


def compare_product_prices(
    receipts: list[dict[str, Any]], *, minimum_observations: int = 2
) -> dict[str, Any]:
    """Track exact normalized product+size matches, separated by currency."""
    groups: dict[tuple[str, str, float, str], list[dict[str, Any]]] = defaultdict(list)
    skipped = 0
    for receipt in receipts:
        for item in receipt.get("items") or []:
            normalized = normalize_product(str(item.get("description") or ""))
            try:
                amount = Decimal(str(item.get("amount")))
                when = date.fromisoformat(str(receipt.get("receipt_date") or "")[:10])
            except (InvalidOperation, TypeError, ValueError):
                skipped += 1
                continue
            if normalized is None or amount <= 0:
                skipped += 1
                continue
            key = (
                normalized["name"], normalized["size_dimension"],
                normalized["size_base_amount"], str(receipt.get("currency") or "Unknown"),
            )
            groups[key].append({
                "date": when.isoformat(), "amount": float(amount),
                "merchant": receipt.get("merchant") or "Not detected",
                "receipt_id": receipt.get("id"),
            })

    comparisons = []
    for (name, dimension, size, currency), observations in groups.items():
        observations.sort(key=lambda row: (row["date"], row["receipt_id"] or 0))
        if len(observations) < minimum_observations:
            continue
        first, latest = observations[0], observations[-1]
        change = latest["amount"] - first["amount"]
        merchant_alerts = []
        by_merchant: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for observation in observations:
            by_merchant[str(observation["merchant"])].append(observation)
        for merchant, merchant_rows in by_merchant.items():
            merchant_rows.sort(key=lambda row: (row["date"], row["receipt_id"] or 0))
            for index, observation in enumerate(merchant_rows):
                prior = merchant_rows[:index]
                if len(prior) < 3:
                    continue
                baseline = sorted(row["amount"] for row in prior)
                typical = baseline[len(baseline) // 2]
                deviation = abs(observation["amount"] - typical) / typical if typical else 0
                if deviation >= 0.5:
                    merchant_alerts.append({
                        "merchant": merchant,
                        "date": observation["date"],
                        "price": observation["amount"],
                        "typical_prior_price": typical,
                        "deviation_percent": deviation * 100,
                        "label": "Needs review",
                    })
        comparisons.append({
            "product": name,
            "package_size": f"{size:g} {dimension}",
            "currency": currency,
            "observations": len(observations),
            "first_date": first["date"],
            "first_price": first["amount"],
            "latest_date": latest["date"],
            "latest_price": latest["amount"],
            "change": change,
            "change_percent": (change / first["amount"] * 100) if first["amount"] else None,
            "merchants": sorted({str(row["merchant"]) for row in observations}),
            "evidence": observations,
            "merchant_price_alerts": merchant_alerts,
            "label": "Observed price change" if change else "No observed change",
        })
    comparisons.sort(key=lambda row: (row["product"], row["currency"], row["package_size"]))
    return {
        "comparisons": comparisons,
        "skipped_unmatched_or_unpriced_items": skipped,
        "size_policy": "Products are compared only when an explicit recognized package size is present and matches.",
    }
