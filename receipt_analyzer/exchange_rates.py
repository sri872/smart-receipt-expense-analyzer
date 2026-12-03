"""Optional Frankfurter exchange rates with persistent cache and offline fallback."""
from __future__ import annotations

import json
import math
import ssl
from datetime import datetime, timedelta, timezone
from urllib.error import URLError, HTTPError
from urllib.request import Request, urlopen
from typing import Any

from .database import DATABASE_PATH, connection, initialize_database


def get_exchange_rate(base: str, quote: str, db_path=DATABASE_PATH, max_age: timedelta = timedelta(hours=12)) -> dict[str, Any]:
    base, quote = base.upper().strip(), quote.upper().strip()
    if len(base) != 3 or len(quote) != 3:
        raise ValueError("Use three-letter currency codes.")
    if base == quote:
        return {"base": base, "quote": quote, "rate": 1.0, "rate_date": datetime.now(timezone.utc).date().isoformat(), "fetched_at": None, "cached": False, "stale": False}
    initialize_database(db_path)
    now = datetime.now(timezone.utc)
    with connection(db_path) as conn:
        cached = conn.execute("SELECT * FROM exchange_rates WHERE base_currency=? AND quote_currency=?", (base, quote)).fetchone()
    if cached:
        fetched = datetime.fromisoformat(cached["fetched_at"])
        if now - fetched <= max_age:
            return {"base": base, "quote": quote, "rate": cached["rate"], "rate_date": cached["rate_date"], "fetched_at": cached["fetched_at"], "cached": True, "stale": False}
    try:
        request = Request(f"https://api.frankfurter.dev/v2/rate/{base.lower()}/{quote.lower()}", headers={"User-Agent": "SmartReceiptAnalyzer/1.0"})
        try:
            import certifi
            ssl_context = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ssl_context = ssl.create_default_context()
        with urlopen(request, timeout=5, context=ssl_context) as response:
            payload = json.load(response)
        rate = float(payload["rate"])
        rate_date = str(payload["date"])
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("The exchange-rate service returned a non-positive rate.")
        datetime.strptime(rate_date, "%Y-%m-%d")
        fetched_at = now.isoformat()
        with connection(db_path) as conn:
            conn.execute(
                "DELETE FROM exchange_rates WHERE base_currency=? AND quote_currency=?",
                (base, quote),
            )
            conn.execute("""INSERT INTO exchange_rates
                (base_currency,quote_currency,rate,rate_date,fetched_at,source)
                VALUES(?,?,?,?,?,?)""",
                (base, quote, rate, rate_date, fetched_at, "Frankfurter"))
        return {"base": base, "quote": quote, "rate": rate, "rate_date": rate_date, "fetched_at": fetched_at, "cached": False, "stale": False}
    except (HTTPError, URLError, TimeoutError, OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        if cached:
            return {"base": base, "quote": quote, "rate": cached["rate"], "rate_date": cached["rate_date"], "fetched_at": cached["fetched_at"], "cached": True, "stale": True, "error": str(exc)}
        return {"base": base, "quote": quote, "rate": None, "rate_date": None, "fetched_at": None, "cached": False, "stale": False, "error": str(exc)}
