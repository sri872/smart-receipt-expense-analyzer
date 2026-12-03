"""Reusable normalization helpers that retain original source values elsewhere."""
from __future__ import annotations

from datetime import datetime
import re
import unicodedata
from typing import Any

from .processing import parse_money


_LEGAL_SUFFIXES = {"inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "company", "co"}
_STOPWORDS = {"the", "and", "for", "with", "from", "at", "of", "a", "an"}


def normalize_merchant_name(value: str | None) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    tokens = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    while tokens and tokens[-1].rstrip(".") in _LEGAL_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def extract_keywords(value: str | None, *, limit: int = 20) -> list[str]:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    tokens = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    return [token for token in tokens if len(token) > 1 and token not in _STOPWORDS and not token.isdecimal()][:limit]


def normalize_receipt_date(value: str | None) -> str | None:
    text = str(value or "").strip()
    formats = (
        "%Y-%m-%d", "%d-%m-%Y", "%m-%d-%Y", "%d/%m/%Y", "%m/%d/%Y",
        "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y",
    )
    for date_format in formats:
        try:
            return datetime.strptime(text, date_format).date().isoformat()
        except ValueError:
            pass
    return None


def normalize_amount(value: str | None) -> Any:
    """Return decimal money while leaving the original string available to callers."""
    if value is None:
        return None
    return parse_money(value)
