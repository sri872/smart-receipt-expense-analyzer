from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .database import CATEGORIES


def _document(receipt: dict[str, Any]) -> str:
    return " ".join(
        str(receipt.get(key) or "")
        for key in ("merchant", "receipt_date", "total", "tax", "currency", "category", "ocr_text", "filename")
    )


def retrieve_receipts(
    question: str, receipts: list[dict[str, Any]], limit: int = 10
) -> list[dict[str, Any]]:
    """Rank the user's saved receipts by local TF-IDF relevance."""
    if not receipts or not question.strip():
        return []
    documents = [_document(receipt) for receipt in receipts]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    try:
        matrix = vectorizer.fit_transform(documents + [question])
    except ValueError as exc:
        if "empty vocabulary" in str(exc):
            return []
        raise
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    ranked = sorted(range(len(receipts)), key=lambda index: scores[index], reverse=True)
    return [
        {**receipts[index], "retrieval_score": float(scores[index])}
        for index in ranked[: max(1, limit)]
        if scores[index] > 0
    ]


def _matching_category(question: str) -> str | None:
    normalized = question.lower()
    for category in CATEGORIES:
        if re.search(rf"\b{re.escape(category.lower())}\b", normalized):
            return category
    aliases = {
        "food": "Food",
        "groceries": "Groceries",
        "grocery": "Groceries",
        "transport": "Transport",
        "shopping": "Shopping",
        "health": "Healthcare",
        "medical": "Healthcare",
        "entertainment": "Entertainment",
        "bills": "Bills",
        "education": "Education",
        "travel": "Travel",
    }
    return next((value for word, value in aliases.items() if re.search(rf"\b{word}\b", normalized)), None)


def _month_bounds(question: str) -> tuple[date, date] | None:
    today = date.today()
    lowered = question.lower()
    first_this_month = today.replace(day=1)
    if re.search(r"\b(this month|current month)\b", lowered):
        return first_this_month, today
    if re.search(r"\b(last month|previous month)\b", lowered):
        end = first_this_month - timedelta(days=1)
        return end.replace(day=1), end
    return None


def _month_match(receipt: dict[str, Any], bounds: tuple[date, date]) -> bool:
    value = receipt.get("receipt_date")
    if not value:
        return False
    try:
        parsed = date.fromisoformat(str(value)[:10])
        return bounds[0] <= parsed <= bounds[1]
    except ValueError:
        return False


def _amount(receipt: dict[str, Any]) -> Decimal | None:
    value = receipt.get("total")
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None


def _tax_amount(receipt: dict[str, Any]) -> Decimal | None:
    value = receipt.get("tax")
    if value is None:
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None


def _currency(receipt: dict[str, Any]) -> str:
    return str(receipt.get("currency") or "Not detected")


def _format_currency_totals(receipts: list[dict[str, Any]]) -> str:
    totals: dict[str, Decimal] = {}
    missing = 0
    for row in receipts:
        amount = _amount(row)
        if amount is None:
            missing += 1
            continue
        code = _currency(row)
        totals[code] = totals.get(code, Decimal("0")) + amount
    result = " · ".join(
        f"{code} {_format_number(value)}" for code, value in sorted(totals.items())
    ) or "No recorded totals"
    if missing:
        result += f" · {missing} receipt(s) have no recorded total"
    return result


def _format_number(value: Decimal | float) -> str:
    return f"{value:,.2f}"


def answer_question(question: str, receipts: list[dict[str, Any]]) -> dict[str, Any]:
    """Answer only from retrieved receipt records and return those records as evidence."""
    if not receipts:
        return {
            "answer": "I couldn't find relevant saved receipt data to answer that. Add receipts or try a more specific question.",
            "receipts": [],
        }

    lowered = question.lower()
    category = _matching_category(question)
    bounds = _month_bounds(question)
    tax_query = bool(re.search(r"\b(tax|gst|vat)\b", lowered))
    merchant_lookup = bool(
        re.search(r"\b(find|search|show|list)\b", lowered)
        and re.search(r"\b(receipt|receipts|transaction|transactions)\b", lowered)
    )
    spend_query = bool(
        re.search(r"\b(how much|spend|spent|expenses|spending|summari[sz]e|summary)\b", lowered)
    )
    structured_query = bool(
        category
        or bounds
        or tax_query
        or spend_query
        or re.search(
            r"\b(summarize|summary|all expenses|overall spending|compare|comparison|trend|"
            r"highest|top|largest|most expensive|recent|latest)\b",
            lowered,
        )
        or re.search(r"\b(which|what).*(merchant).*(most|highest)|merchant.*(most|highest)", lowered)
        or re.search(r"\b(category).*(most|highest)|most.*category", lowered)
    )
    if structured_query:
        ranked = retrieve_receipts(question, receipts, limit=len(receipts))
        scores = {row.get("id"): row["retrieval_score"] for row in ranked}
        retrieved = [
            {**row, "retrieval_score": scores.get(row.get("id"), 0.0)}
            for row in receipts
        ]
    else:
        retrieved = retrieve_receipts(question, receipts, limit=max(10, len(receipts)))
    if not retrieved:
        return {
            "answer": "I couldn't find relevant saved receipt data to answer that. Add receipts or try a more specific question.",
            "receipts": [],
        }

    candidates = retrieved
    if category:
        candidates = [row for row in candidates if row.get("category") == category]
    if bounds:
        candidates = [row for row in candidates if _month_match(row, bounds)]
    if category or bounds:
        if not candidates:
            qualifier = category or "that period"
            return {
                "answer": f"I couldn't find saved receipts matching {qualifier}.",
                "receipts": [],
            }

    evidence = candidates[:10]
    if re.search(r"\b(which|what).*(merchant).*(most|highest)|merchant.*(most|highest)", lowered):
        totals: dict[tuple[str, str], Decimal] = {}
        for row in candidates:
            merchant = row.get("merchant") or "Not detected"
            amount = _amount(row)
            if amount is None:
                continue
            key = (_currency(row), merchant)
            totals[key] = totals.get(key, Decimal("0")) + amount
        winners: dict[str, tuple[str, Decimal]] = {}
        for (code, merchant), amount in totals.items():
            if code not in winners or amount > winners[code][1]:
                winners[code] = (merchant, amount)
        message = "Highest merchant spend by currency: " + "; ".join(
            f"{code}: {merchant} ({_format_number(amount)})"
            for code, (merchant, amount) in sorted(winners.items())
        ) + "." if winners else "No saved receipt totals are available to compare merchants."
        winner_keys = {(code, merchant) for code, (merchant, _) in winners.items()}
        evidence = [
            row for row in candidates
            if (_currency(row), row.get("merchant") or "Not detected") in winner_keys
        ]
    elif re.search(r"\b(category).*(most|highest)|most.*category", lowered):
        totals: dict[tuple[str, str], Decimal] = {}
        for row in retrieved:
            name = row.get("category") or "Other"
            amount = _amount(row)
            if amount is None:
                continue
            key = (_currency(row), name)
            totals[key] = totals.get(key, Decimal("0")) + amount
        winners: dict[str, tuple[str, Decimal]] = {}
        for (code, name), amount in totals.items():
            if code not in winners or amount > winners[code][1]:
                winners[code] = (name, amount)
        message = "Highest-spending category by currency: " + "; ".join(
            f"{code}: {name} ({_format_number(amount)})"
            for code, (name, amount) in sorted(winners.items())
        ) + "." if winners else "No saved receipt totals are available to compare categories."
        winner_keys = {(code, name) for code, (name, _) in winners.items()}
        evidence = [
            row for row in retrieved
            if (_currency(row), row.get("category") or "Other") in winner_keys
        ]
    elif tax_query:
        tax_rows = [row for row in candidates if _tax_amount(row) is not None]
        tax_totals: dict[str, Decimal] = {}
        for row in tax_rows:
            code = _currency(row)
            tax_totals[code] = tax_totals.get(code, Decimal("0")) + (_tax_amount(row) or Decimal("0"))
        evidence = tax_rows[:10]
        if tax_totals:
            message = "Recorded tax paid by currency: " + " · ".join(
                f"{code} {_format_number(amount)}"
                for code, amount in sorted(tax_totals.items())
            ) + f" across {len(tax_rows)} receipt(s) with recorded tax."
        else:
            message = "No saved receipts include a recorded tax amount."
    elif merchant_lookup:
        evidence = candidates[:10]
        if evidence:
            message = "Matching saved receipts: " + "; ".join(
                f"#{row.get('id', '?')} {row.get('merchant') or 'Not detected'} "
                f"on {row.get('receipt_date') or 'date not detected'} "
                f"({_currency(row)} {_format_number(_amount(row))})"
                for row in evidence
            ) + "."
        else:
            message = "I couldn't find saved receipts matching that merchant or query."
    elif re.search(r"\b(highest|top|largest|most expensive)\b", lowered):
        evidence = []
        for code in sorted({_currency(row) for row in candidates}):
            evidence.extend(
                sorted(
                    [
                        row for row in candidates
                        if _currency(row) == code and _amount(row) is not None
                    ],
                    key=lambda row: _amount(row) or Decimal("0"),
                    reverse=True,
                )[:5]
            )
        message = "Highest recorded expenses: " + "; ".join(
            f"{row.get('merchant') or 'Not detected'} ({_currency(row)} {_format_number(_amount(row))})"
            for row in evidence
        ) + "." if evidence else "No saved receipt totals are available to rank."
    elif re.search(r"\b(recent|latest)\b", lowered):
        evidence = sorted(
            candidates,
            key=lambda row: str(row.get("receipt_date") or row.get("created_at") or ""),
            reverse=True,
        )[:5]
        message = "Recent saved expenses: " + "; ".join(
            f"{row.get('merchant') or 'Not detected'} on {row.get('receipt_date') or 'date not detected'} "
            f"({_currency(row)} {_format_number(_amount(row)) if _amount(row) is not None else 'amount not recorded'})"
            for row in evidence
        ) + "."
    elif re.search(r"\b(compare|comparison|trend)\b", lowered) and "month" in lowered:
        monthly: dict[tuple[str, str], Decimal] = {}
        for row in retrieved:
            day = str(row.get("receipt_date") or "")
            amount = _amount(row)
            if len(day) >= 7 and amount is not None:
                key = (day[:7], _currency(row))
                monthly[key] = monthly.get(key, Decimal("0")) + amount
        comparisons = []
        for code in sorted({currency for _, currency in monthly}):
            months = sorted(
                (month, amount)
                for (month, currency), amount in monthly.items()
                if currency == code
            )
            if len(months) >= 2:
                comparisons.append((code, months[-2:]))
        if not comparisons:
            message = "There aren't enough dated receipts in the retrieved records to compare two months."
        else:
            message = "Recorded monthly totals by currency: " + "; ".join(
                f"{code}: {recent[0][0]} {_format_number(recent[0][1])}, {recent[1][0]} {_format_number(recent[1][1])}"
                for code, recent in comparisons
            ) + "."
    elif category or bounds or spend_query or re.search(r"\b(total)\b", lowered):
        descriptor = category or ("this period" if bounds else "the retrieved receipts")
        message = f"Recorded spending for {descriptor}: {_format_currency_totals(candidates)} across {len(candidates)} receipt(s)."
    else:
        message = f"I found {len(evidence)} relevant saved receipt(s). Their recorded total is {_format_currency_totals(evidence)}. Ask about a category, month, merchant, highest expenses, or recent receipts for a focused answer."

    return {"answer": message, "receipts": evidence}
