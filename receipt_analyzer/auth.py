"""Single-account local authentication using stdlib scrypt and persistent throttling."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
import re
from typing import Any

from .database import DATABASE_PATH, connection, initialize_database


MAX_FAILURES = 5
LOCKOUT = timedelta(minutes=15)
SESSION_TIMEOUT = timedelta(minutes=30)
_USERNAME = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


def account_exists(db_path=DATABASE_PATH) -> bool:
    initialize_database(db_path)
    with connection(db_path) as conn:
        return conn.execute("SELECT 1 FROM app_auth WHERE id=1").fetchone() is not None


def _derive(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=64)


def create_account(username: str, password: str, confirmation: str, db_path=DATABASE_PATH) -> None:
    username = username.strip()
    if not _USERNAME.fullmatch(username):
        raise ValueError("Username must be 3–32 characters using letters, numbers, dot, underscore, or hyphen.")
    if len(password) < 12:
        raise ValueError("Use a password with at least 12 characters.")
    if password != confirmation:
        raise ValueError("The passwords do not match.")
    initialize_database(db_path)
    salt = os.urandom(16)
    derived = _derive(password, salt)
    with connection(db_path) as conn:
        if conn.execute("SELECT 1 FROM app_auth WHERE id=1").fetchone():
            raise ValueError("A local account is already configured.")
        conn.execute(
            "INSERT INTO app_auth(id, username, salt, password_hash) VALUES (1, ?, ?, ?)",
            (username, salt, derived),
        )


def authenticate(username: str, password: str, db_path=DATABASE_PATH, *, now: datetime | None = None) -> dict[str, Any]:
    initialize_database(db_path)
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    with connection(db_path) as conn:
        row = conn.execute("SELECT * FROM app_auth WHERE id=1").fetchone()
        if row is None:
            return {"ok": False, "reason": "setup_required"}
        locked_until = datetime.fromisoformat(row["locked_until"]) if row["locked_until"] else None
        if locked_until and now < locked_until:
            return {"ok": False, "reason": "locked", "retry_at": locked_until.isoformat()}
        candidate = _derive(password, bytes(row["salt"]))
        valid = hmac.compare_digest(str(username).strip().casefold(), str(row["username"]).casefold()) and hmac.compare_digest(candidate, bytes(row["password_hash"]))
        if valid:
            conn.execute("UPDATE app_auth SET failed_attempts=0, locked_until=NULL WHERE id=1")
            return {"ok": True, "username": row["username"]}
        failures = int(row["failed_attempts"]) + 1
        locked = now + LOCKOUT if failures >= MAX_FAILURES else None
        conn.execute("UPDATE app_auth SET failed_attempts=?, locked_until=? WHERE id=1", (failures, locked.isoformat() if locked else None))
        return {"ok": False, "reason": "locked" if locked else "invalid", "retry_at": locked.isoformat() if locked else None}


def session_is_expired(last_activity: datetime, *, now: datetime | None = None) -> bool:
    now = now or datetime.now(timezone.utc)
    if last_activity.tzinfo is None:
        last_activity = last_activity.replace(tzinfo=timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now - last_activity >= SESSION_TIMEOUT
