from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .analytics import unique_receipts
from .budget import budget_status
from .database import CATEGORIES, category_equivalents


def _document(receipt: dict[str, Any]) -> str:
    fields = [
        str(receipt.get(key) or "")
        for key in ("merchant", "receipt_date", "total", "tax", "currency", "category", "ocr_text", "filename")
    ]
    fields.extend(
        str(item.get("description") or "")
        for item in receipt.get("items") or []
        if isinstance(item, dict)
    )
    return " ".join(fields)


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


_CATEGORY_SYNONYMS = {
    "groceries": "Groceries",
    "grocery": "Groceries",
    "clothing": "Clothing & Apparel",
    "clothes": "Clothing & Apparel",
    "apparel": "Clothing & Apparel",
    "food": "Food & Dining",
    "dining": "Food & Dining",
    "restaurant": "Food & Dining",
    "meal": "Food & Dining",
    "electronics": "Electronics",
    "electronic": "Electronics",
    "device": "Electronics",
    "healthcare": "Healthcare & Pharmacy",
    "health": "Healthcare & Pharmacy",
    "medical": "Healthcare & Pharmacy",
    "pharmacy": "Healthcare & Pharmacy",
    "transportation": "Transportation",
    "transport": "Transportation",
    "transit": "Transportation",
    "gas station": "Fuel",
    "petrol": "Fuel",
    "gasoline": "Fuel",
    "fuel": "Fuel",
    "entertainment": "Entertainment",
    "movie": "Entertainment",
    "cinema": "Entertainment",
    "shopping": "Shopping & Lifestyle",
    "lifestyle": "Shopping & Lifestyle",
    "utilities": "Utilities & Bills",
    "utility": "Utilities & Bills",
    "bills": "Utilities & Bills",
    "gas bill": "Utilities & Bills",
    "electric bill": "Utilities & Bills",
    "education": "Education",
    "school": "Education",
    "travel": "Travel",
    "trip": "Travel",
    "vacation": "Travel",
    "personal care": "Personal Care",
    "grooming": "Personal Care",
    "beauty": "Personal Care",
}


def _matching_category(question: str) -> str | None:
    normalized = question.lower()
    for category in CATEGORIES:
        if re.search(rf"\b{re.escape(category.lower())}\b", normalized):
            return category
    for word, value in sorted(
        _CATEGORY_SYNONYMS.items(), key=lambda item: len(item[0]), reverse=True
    ):
        if re.search(rf"\b{re.escape(word)}\b", normalized):
            return value
    return None


def _category_matches(record: dict[str, Any], category: str) -> bool:
    return str(record.get("category") or "Other") in category_equivalents(category)


def _month_bounds(
    question: str, today: date | None = None
) -> tuple[date, date] | None:
    today = today or date.today()
    lowered = question.lower()
    first_this_month = today.replace(day=1)
    if re.search(r"\b(this month|current month)\b", lowered):
        return first_this_month, today
    if re.search(r"\b(last month|previous month)\b", lowered):
        end = first_this_month - timedelta(days=1)
        return end.replace(day=1), end
    return None


def _year_bounds(
    question: str, today: date | None = None
) -> tuple[date, date] | None:
    today = today or date.today()
    lowered = question.lower()
    if re.search(r"\b(last|previous)\s+year\b", lowered):
        year = today.year - 1
    elif re.search(r"\b(this|current)\s+year\b", lowered):
        year = today.year
    else:
        explicit_year = re.search(r"\b(?:19|20)\d{2}\b", lowered)
        if explicit_year:
            year = int(explicit_year.group())
        elif re.search(r"\b(year|yearly|annual|annually)\b", lowered):
            year = today.year
        else:
            return None
    return date(year, 1, 1), date(year, 12, 31)


def _month_match(receipt: dict[str, Any], bounds: tuple[date, date]) -> bool:
    value = receipt.get("receipt_date")
    if not value:
        return False
    try:
        parsed = date.fromisoformat(str(value)[:10])
        return bounds[0] <= parsed <= bounds[1]
    except ValueError:
        return False


def _receipt_date(receipt: dict[str, Any]) -> date | None:
    value = receipt.get("receipt_date")
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _previous_month_bounds(today: date) -> tuple[date, date]:
    first_this_month = today.replace(day=1)
    last_previous_month = first_this_month - timedelta(days=1)
    return last_previous_month.replace(day=1), last_previous_month


def _amount(receipt: dict[str, Any]) -> Decimal | None:
    value = receipt.get("total")
    if value is None or value == "":
        return None
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return amount if amount.is_finite() else None


def _tax_amount(receipt: dict[str, Any]) -> Decimal | None:
    value = receipt.get("tax")
    if value is None:
        return None
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return amount if amount.is_finite() else None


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


def answer_question(
    question: str,
    receipts: list[dict[str, Any]],
    budgets: list[dict[str, Any]] | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Answer only from retrieved receipt records and return those records as evidence."""
    receipts = unique_receipts(receipts)
    if not receipts:
        return {
            "answer": "I couldn't find relevant saved receipt data to answer that. Add receipts or try a more specific question.",
            "receipts": [],
        }

    lowered = question.lower()
    category = _matching_category(question)
    today = today or date.today()
    bounds = _month_bounds(question, today)
    year_bounds = _year_bounds(question, today)
    compare_current_previous = bool(
        re.search(r"\b(compar\w*|versus|vs\.?)\b", lowered)
        and re.search(r"\b(this|current)\s+month\b", lowered)
        and re.search(r"\b(last|previous)\s+month\b", lowered)
    )
    average_daily_query = bool(
        re.search(r"\b(average|avg)\b", lowered)
        and re.search(r"\b(daily|per\s+day)\b", lowered)
    )
    increase_query = bool(re.search(r"\b(increas|ris|grew|growth)\w*\b", lowered))
    category_increase_query = bool(
        re.search(r"\b(category|categories|expense|expenses|spending)\b", lowered)
        and increase_query
    )
    top_merchant_query = bool(
        re.search(r"\b(top|highest|most|rank|largest)\b", lowered)
        and re.search(r"\bmerchants?\b", lowered)
    )
    budget_query = bool(re.search(r"\bbudget\b", lowered))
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
        or year_bounds
        or compare_current_previous
        or average_daily_query
        or category_increase_query
        or increase_query
        or top_merchant_query
        or budget_query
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
        candidates = [row for row in candidates if _category_matches(row, category)]
    if bounds and not compare_current_previous:
        candidates = [row for row in candidates if _month_match(row, bounds)]
    if year_bounds:
        candidates = [
            row for row in candidates
            if (day := _receipt_date(row)) is not None
            and year_bounds[0] <= day <= year_bounds[1]
        ]
    if (category or bounds or year_bounds) and not candidates and not compare_current_previous:
        qualifier = category or ("that year" if year_bounds else "that period")
        return {
            "answer": f"I couldn't find saved receipts matching {qualifier}.",
            "receipts": [],
        }
    if category or (bounds and not compare_current_previous) or year_bounds:
        if not candidates:
            qualifier = category or "that period"
            return {
                "answer": f"I couldn't find saved receipts matching {qualifier}.",
                "receipts": [],
            }

    evidence = candidates[:10]
    if top_merchant_query:
        totals: dict[tuple[str, str], Decimal] = {}
        for row in candidates:
            amount = _amount(row)
            if amount is None:
                continue
            merchant = str(row.get("merchant") or "Not detected")
            key = (_currency(row), merchant)
            totals[key] = totals.get(key, Decimal("0")) + amount
        ranked: dict[str, list[tuple[str, Decimal]]] = {}
        for (code, merchant), amount in totals.items():
            ranked.setdefault(code, []).append((merchant, amount))
        top_rows = {
            code: sorted(rows, key=lambda item: (-item[1], item[0]))[:5]
            for code, rows in ranked.items()
        }
        message = (
            "Top merchant spending by currency: " + "; ".join(
                f"{code}: " + ", ".join(
                    f"{merchant} ({_format_number(amount)})"
                    for merchant, amount in rows
                )
                for code, rows in sorted(top_rows.items())
            ) + "."
            if top_rows
            else "No saved receipt totals are available to rank merchants."
        )
        merchant_keys = {
            (code, merchant)
            for code, rows in top_rows.items()
            for merchant, _ in rows
        }
        evidence = [
            row for row in candidates
            if (_currency(row), str(row.get("merchant") or "Not detected")) in merchant_keys
        ][:10]
    elif re.search(r"\b(which|what).*(merchant).*(most|highest)|merchant.*(most|highest)", lowered):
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
    elif (
        re.search(r"\b(category).*(most|highest)|most.*category", lowered)
        and not category_increase_query
    ):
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
    elif average_daily_query:
        dated = [
            row for row in candidates
            if _receipt_date(row) is not None and _amount(row) is not None
        ]
        if bounds:
            dated = [row for row in dated if _month_match(row, bounds)]
        if not dated:
            evidence = []
            message = "I couldn't calculate average daily spending because there are no dated receipts with recorded totals for that period."
        else:
            days = [_receipt_date(row) for row in dated]
            start_day, end_day = min(days), max(days)
            if bounds:
                start_day, end_day = bounds
            elapsed_days = (end_day - start_day).days + 1
            totals: dict[str, Decimal] = {}
            for row in dated:
                currency_code = _currency(row)
                totals[currency_code] = totals.get(currency_code, Decimal("0")) + (
                    _amount(row) or Decimal("0")
                )
            daily = " · ".join(
                f"{code} {_format_number(total / elapsed_days)} per day"
                for code, total in sorted(totals.items())
            )
            message = (
                f"Average recorded spending per calendar day from {start_day.isoformat()} "
                f"through {end_day.isoformat()} ({elapsed_days} day(s)): {daily}. "
                "Only days within this date span are included; currencies remain separate."
            )
            evidence = dated[:10]
    elif category_increase_query or compare_current_previous:
        current_start = today.replace(day=1)
        previous_start, previous_end = _previous_month_bounds(today)
        month_totals: dict[tuple[str, str, str], Decimal] = {}
        relevant = []
        for row in candidates:
            day = _receipt_date(row)
            amount = _amount(row)
            if day is None or amount is None:
                continue
            period = (
                "current" if current_start <= day <= today
                else "previous" if previous_start <= day <= previous_end
                else None
            )
            if period is None:
                continue
            name = str(row.get("category") or "Other")
            currency_code = _currency(row)
            key = (currency_code, name, period)
            month_totals[key] = month_totals.get(key, Decimal("0")) + amount
            relevant.append(row)
        if not relevant:
            message = "I couldn't compare categories because there are no dated receipts with recorded totals in this month or last month."
            evidence = []
        elif category_increase_query:
            differences = []
            currencies = sorted({key[0] for key in month_totals})
            categories = sorted({key[1] for key in month_totals})
            for currency_code in currencies:
                for name in categories:
                    current = month_totals.get((currency_code, name, "current"), Decimal("0"))
                    previous = month_totals.get((currency_code, name, "previous"), Decimal("0"))
                    differences.append((currency_code, name, current - previous, current, previous))
            winners: dict[str, tuple[str, Decimal, Decimal, Decimal]] = {}
            for currency_code, name, difference, current, previous in differences:
                if currency_code not in winners or difference > winners[currency_code][1]:
                    winners[currency_code] = (name, difference, current, previous)
            increased = [
                (currency_code, name, difference, current, previous)
                for currency_code, (name, difference, current, previous) in winners.items()
                if difference > 0
            ]
            if increased:
                message = "Largest category increase by currency from last month to this month: " + "; ".join(
                    f"{code}: {name} increased by {_format_number(difference)} "
                    f"({_format_number(previous)} to {_format_number(current)})"
                    for code, name, difference, current, previous in sorted(increased)
                ) + "."
            else:
                message = "No category has higher recorded spending this month than last month."
            evidence = relevant[:10]
        else:
            currencies = sorted({key[0] for key in month_totals})
            message = "Recorded spending comparison by currency: " + "; ".join(
                f"{code}: {previous_start:%Y-%m} "
                f"{_format_number(sum((value for (c, _, period), value in month_totals.items() if c == code and period == 'previous'), Decimal('0')))}, "
                f"{current_start:%Y-%m} "
                f"{_format_number(sum((value for (c, _, period), value in month_totals.items() if c == code and period == 'current'), Decimal('0')))}"
                for code in currencies
            ) + "."
            evidence = relevant[:10]
    elif budget_query:
        target_month = bounds[0].strftime("%Y-%m") if bounds else today.strftime("%Y-%m")
        statuses = budget_status(budgets or [], receipts, target_month)
        if not statuses:
            evidence = []
            message = (
                f"No monthly budgets are saved for {target_month}; "
                "I can't determine whether spending is over budget."
            )
        else:
            message = "Recorded budget utilization for " + target_month + ": " + "; ".join(
                f"{row['category']} ({row['currency']}) "
                f"{_format_number(Decimal(str(row['spent'])))} / "
                f"{_format_number(Decimal(str(row['amount'])))} "
                f"({row['utilization']:.0%})"
                + (" - over budget" if row["over_budget"] else "")
                for row in statuses
            ) + "."
            matching_currencies = {
                str(row["currency"]).upper() for row in statuses
            }
            matching_categories: set[str] = set()
            for row in statuses:
                matching_categories.update(category_equivalents(str(row["category"])))
            evidence = [
                row for row in receipts
                if _receipt_date(row)
                and _receipt_date(row).strftime("%Y-%m") == target_month
                and _currency(row).upper() in matching_currencies
                and str(row.get("category") or "Other") in matching_categories
            ][:10]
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
    elif category or bounds or year_bounds or spend_query or re.search(r"\b(total)\b", lowered):
        descriptor = category or (
            "that year" if year_bounds else "this period" if bounds else "the retrieved receipts"
        )
        message = f"Recorded spending for {descriptor}: {_format_currency_totals(candidates)} across {len(candidates)} receipt(s)."
    else:
        message = f"I found {len(evidence)} relevant saved receipt(s). Their recorded total is {_format_currency_totals(evidence)}. Ask about a category, month, merchant, highest expenses, or recent receipts for a focused answer."

    return {"answer": message, "receipts": evidence}
