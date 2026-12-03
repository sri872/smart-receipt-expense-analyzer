from __future__ import annotations

import json
import re
import ssl
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import certifi

from .database import DATABASE_PATH, get_cached_exchange_rates, store_exchange_rates


SUPPORTED_CURRENCIES = (
    "INR", "USD", "EUR", "GBP", "CAD", "AUD", "CHF", "CNY", "JPY", "SGD",
    "HKD", "NZD", "SEK", "NOK", "DKK", "PLN", "CZK", "HUF", "RON", "TRY",
    "ZAR", "MXN", "BRL", "ILS", "KRW", "THB", "IDR", "MYR", "PHP", "ISK",
)
EXCHANGE_RATE_SOURCE = "Frankfurter (https://api.frankfurter.dev)"
_API_URL = "https://api.frankfurter.dev/v1/latest"


def fetch_exchange_rates(base_currency: str, timeout: float = 8.0) -> dict[str, Any]:
    base = base_currency.upper()
    if not base.isascii() or not base.isalpha() or len(base) != 3:
        raise ValueError("Base currency must be a three-letter currency code.")
    url = f"{_API_URL}?{urlencode({'from': base})}"
    request = Request(url, headers={"Accept": "application/json"})
    context = ssl.create_default_context(cafile=certifi.where())
    with urlopen(request, timeout=timeout, context=context) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("base") != base:
        raise ValueError("Exchange-rate provider returned an unexpected base currency.")
    rate_date = str(payload.get("date") or "")
    try:
        datetime.strptime(rate_date, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("Exchange-rate provider returned an invalid rate date.") from exc
    raw_rates = payload.get("rates")
    if not isinstance(raw_rates, dict):
        raise ValueError("Exchange-rate provider returned no rates.")
    rates: dict[str, float] = {base: 1.0}
    for raw_currency, raw_rate in raw_rates.items():
        currency = str(raw_currency).upper()
        if currency == base or not re.fullmatch(r"[A-Z]{3}", currency):
            continue
        try:
            value = Decimal(str(raw_rate))
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ValueError(f"Exchange-rate provider returned an invalid {currency} rate.") from exc
        if not value.is_finite() or value <= 0:
            raise ValueError(f"Exchange-rate provider returned an invalid {currency} rate.")
        rates[currency] = float(value)
    if len(rates) == 1 and len(SUPPORTED_CURRENCIES) > 1:
        raise ValueError("Exchange-rate provider returned no supported quote currencies.")
    return {
        "base_currency": base,
        "rate_date": rate_date,
        "rates": rates,
        "source": EXCHANGE_RATE_SOURCE,
    }


def get_exchange_rates(
    base_currency: str,
    db_path: str | Path | None = None,
    fetcher: Callable[[str], dict[str, Any]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    base = base_currency.upper()
    if not re.fullmatch(r"[A-Z]{3}", base):
        raise ValueError("Base currency must be a three-letter currency code.")
    fetch = fetcher or fetch_exchange_rates
    fetched_at = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    try:
        result = fetch(base)
        if result.get("base_currency") != base:
            raise ValueError("Exchange-rate result has a mismatched base currency.")
        rate_date = str(result.get("rate_date") or "")
        datetime.strptime(rate_date, "%Y-%m-%d")
        raw_rates = result.get("rates")
        if not isinstance(raw_rates, dict):
            raise ValueError("Exchange-rate result has no rates.")
        rates: dict[str, float] = {base: 1.0}
        for currency, raw_rate in raw_rates.items():
            code = str(currency).upper()
            if not re.fullmatch(r"[A-Z]{3}", code) or code == base:
                continue
            rate = Decimal(str(raw_rate))
            if not rate.is_finite() or rate <= 0:
                raise ValueError(f"Invalid exchange rate for {code}.")
            rates[code] = float(rate)
        if len(rates) == 1 and len(SUPPORTED_CURRENCIES) > 1:
            raise ValueError("Exchange-rate result contains no supported currencies.")
        source = str(result.get("source") or EXCHANGE_RATE_SOURCE)
        store_exchange_rates(base, rates, rate_date, fetched_at, source, db_path or DATABASE_PATH)
        return {
            "base_currency": base,
            "rate_date": rate_date,
            "fetched_at": fetched_at,
            "source": source,
            "rates": rates,
            "fresh": True,
            "error": None,
        }
    except (
        OSError, URLError, TimeoutError, ValueError, InvalidOperation, json.JSONDecodeError
    ) as exc:
        cached = get_cached_exchange_rates(base, db_path or DATABASE_PATH)
        if cached is None:
            return {
                "base_currency": base,
                "rate_date": None,
                "fetched_at": None,
                "source": None,
                "rates": {},
                "fresh": False,
                "error": str(exc),
            }
        return {
            **cached,
            "fresh": False,
            "error": str(exc),
        }

def convert_amount(
    amount: Decimal | float | str,
    source_currency: str,
    base_currency: str,
    rates: dict[str, float | Decimal],
) -> Decimal | None:
    source = source_currency.upper()
    base = base_currency.upper()
    try:
        value = Decimal(str(amount))
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not value.is_finite():
        return None
    if source == base:
        return value
    raw_rate = rates.get(source)
    if raw_rate is None:
        return None
    try:
        rate = Decimal(str(raw_rate))
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not rate.is_finite() or rate <= 0:
        return None
    return value / rate


def converted_total(
    receipts: list[dict[str, Any]],
    base_currency: str,
    rates: dict[str, float | Decimal],
) -> dict[str, Any]:
    total = Decimal("0")
    missing_currencies: set[str] = set()
    missing_totals = 0
    converted_receipts = 0
    for receipt in receipts:
        raw_amount = receipt.get("total")
        if raw_amount is None:
            missing_totals += 1
            continue
        currency = str(receipt.get("currency") or "").upper()
        if not currency:
            missing_currencies.add("Not detected")
            continue
        amount = convert_amount(raw_amount, currency, base_currency, rates)
        if amount is None:
            missing_currencies.add(currency)
            continue
        total += amount
        converted_receipts += 1
    return {
        "total": total if not missing_currencies else None,
        "converted_receipts": converted_receipts,
        "missing_totals": missing_totals,
        "missing_currencies": sorted(missing_currencies),
    }
