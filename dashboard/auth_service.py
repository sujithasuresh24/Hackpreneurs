"""
Real PostgreSQL authentication backend for HackPreneurs using psycopg (v3):
- Reads DATABASE_URL from environment variables / .env / st.secrets (never hardcoded)
- Automatically creates users, auth_sessions, and password_resets tables on first run
- Stores only bcrypt password hashes and SHA-256 token/OTP hashes
- Uses parameterised queries (%s) throughout
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import smtplib
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote_plus

import bcrypt
import psycopg
from dotenv import load_dotenv
from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
SESSION_TTL_DAYS = 14
OTP_TTL_MINUTES = 10


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def get_database_url() -> str:
    """
    Resolve PostgreSQL DATABASE_URL from environment variables or st.secrets.
    Falls back to DB_HOST / DB_PORT / DB_NAME / DB_USER / DB_PASSWORD if set.
    Never hardcodes any password.
    """
    secret_map: dict[str, Any] = {}
    try:
        import streamlit as st

        if hasattr(st, "secrets"):
            secret_map = dict(st.secrets)
    except Exception:
        secret_map = {}

    url = (os.getenv("DATABASE_URL") or str(secret_map.get("DATABASE_URL") or "")).strip()
    if url:
        return url

    host = (os.getenv("DB_HOST") or str(secret_map.get("DB_HOST") or "localhost")).strip()
    port = (os.getenv("DB_PORT") or str(secret_map.get("DB_PORT") or "5432")).strip()
    dbname = (os.getenv("DB_NAME") or str(secret_map.get("DB_NAME") or "")).strip()
    user = (os.getenv("DB_USER") or str(secret_map.get("DB_USER") or "")).strip()
    password = os.getenv("DB_PASSWORD") or str(secret_map.get("DB_PASSWORD") or "")

    if dbname and user and password:
        return f"postgresql://{quote_plus(user)}:{quote_plus(password)}@{host}:{port}/{dbname}"

    raise RuntimeError(
        "DATABASE_URL is not configured. Set DATABASE_URL in .env or .streamlit/secrets.toml."
    )


def get_pg_connection(conn_factory: Callable[..., Any] | None = None) -> Any:
    """Open a psycopg v3 connection using DATABASE_URL."""
    dsn = get_database_url()
    if conn_factory is not None:
        return conn_factory(dsn)
    return psycopg.connect(dsn, row_factory=dict_row, connect_timeout=5)


def init_auth_tables(conn_factory: Callable[..., Any] | None = None) -> None:
    """Create PostgreSQL auth tables automatically on first run."""
    with get_pg_connection(conn_factory) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );

                CREATE TABLE IF NOT EXISTS auth_sessions (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    token_hash TEXT NOT NULL UNIQUE,
                    expires_at TIMESTAMPTZ NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );

                CREATE TABLE IF NOT EXISTS password_resets (
                    id SERIAL PRIMARY KEY,
                    email TEXT NOT NULL,
                    otp_hash TEXT NOT NULL,
                    expires_at TIMESTAMPTZ NOT NULL,
                    used BOOLEAN NOT NULL DEFAULT FALSE,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
        conn.commit()


def validate_email(email: str) -> str | None:
    e = (email or "").strip()
    if not e or not EMAIL_RE.match(e):
        return "Please enter a valid email address."
    return None


def validate_password(password: str) -> str | None:
    if not password or len(password) < 8:
        return "Password must be at least 8 characters long."
    if not re.search(r"[A-Za-z]", password):
        return "Password must include at least one letter."
    if not re.search(r"[0-9]", password):
        return "Password must include at least one number."
    return None


def register_user(
    name: str,
    email: str,
    password: str,
    confirm_password: str,
    conn_factory: Callable[..., Any] | None = None,
) -> tuple[bool, str]:
    """Register a new user in PostgreSQL with bcrypt-hashed password."""
    clean_name = (name or "").strip()
    clean_email = (email or "").strip().lower()

    if len(clean_name) < 2:
        return False, "Please enter your full name (at least 2 characters)."
    err = validate_email(clean_email)
    if err:
        return False, err
    err = validate_password(password)
    if err:
        return False, err
    if password != confirm_password:
        return False, "Passwords do not match."

    pw_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

    try:
        init_auth_tables(conn_factory)
        with get_pg_connection(conn_factory) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO users (name, email, password_hash, created_at) VALUES (%s, %s, %s, %s)",
                    (clean_name, clean_email, pw_hash, _utcnow()),
                )
            conn.commit()
        return True, "Account created successfully. You can now sign in."
    except UniqueViolation:
        return False, "An account with this email already exists."
    except Exception as exc:
        return False, f"Database error during registration: {exc}"


def authenticate_user(
    email: str,
    password: str,
    conn_factory: Callable[..., Any] | None = None,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Verify email and bcrypt password against PostgreSQL."""
    clean_email = (email or "").strip().lower()
    if not clean_email or not password:
        return False, None, "Please enter both email and password."

    try:
        init_auth_tables(conn_factory)
        with get_pg_connection(conn_factory) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, name, email, password_hash FROM users WHERE email = %s",
                    (clean_email,),
                )
                row = cur.fetchone()
    except Exception as exc:
        return False, None, f"Database connection error: {exc}"

    if row is None:
        return False, None, "Invalid email or password."

    stored_hash = row["password_hash"].encode("utf-8")
    if not bcrypt.checkpw(password.encode("utf-8"), stored_hash):
        return False, None, "Invalid email or password."

    return True, {"id": row["id"], "name": row["name"], "email": row["email"]}, "Signed in."


def create_remember_token(
    user_id: int,
    ttl_days: int = SESSION_TTL_DAYS,
    conn_factory: Callable[..., Any] | None = None,
) -> str:
    """Create a secure expiring session token in PostgreSQL; store only its SHA-256 hash."""
    init_auth_tables(conn_factory)
    raw_token = secrets.token_urlsafe(32)
    token_hash = _hash_token(raw_token)
    now = _utcnow()
    expires = now + timedelta(days=ttl_days)

    with get_pg_connection(conn_factory) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO auth_sessions (user_id, token_hash, expires_at, created_at) VALUES (%s, %s, %s, %s)",
                (user_id, token_hash, expires, now),
            )
        conn.commit()
    return raw_token


def verify_remember_token(
    raw_token: str,
    conn_factory: Callable[..., Any] | None = None,
) -> dict[str, Any] | None:
    """Return user dict if PostgreSQL session token exists and is not expired, else None."""
    if not raw_token:
        return None
    token_hash = _hash_token(raw_token)
    now = _utcnow()

    try:
        init_auth_tables(conn_factory)
        with get_pg_connection(conn_factory) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT u.id, u.name, u.email, s.expires_at
                    FROM auth_sessions s
                    JOIN users u ON u.id = s.user_id
                    WHERE s.token_hash = %s
                    """,
                    (token_hash,),
                )
                row = cur.fetchone()
                if row is None:
                    return None
                exp = row["expires_at"]
                if isinstance(exp, str):
                    exp = datetime.fromisoformat(exp)
                if exp <= now:
                    cur.execute("DELETE FROM auth_sessions WHERE token_hash = %s", (token_hash,))
                    conn.commit()
                    return None
        return {"id": row["id"], "name": row["name"], "email": row["email"]}
    except Exception:
        return None


def revoke_remember_token(
    raw_token: str,
    conn_factory: Callable[..., Any] | None = None,
) -> None:
    """Delete a remember-me token from PostgreSQL on logout."""
    if not raw_token:
        return
    try:
        with get_pg_connection(conn_factory) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM auth_sessions WHERE token_hash = %s", (_hash_token(raw_token),))
            conn.commit()
    except Exception:
        pass


def _get_smtp_config() -> dict[str, Any]:
    """Read SMTP settings from environment variables or Streamlit secrets."""
    secret_map: dict[str, Any] = {}
    try:
        import streamlit as st

        if hasattr(st, "secrets"):
            secret_map = dict(st.secrets)
    except Exception:
        secret_map = {}

    def _get(key: str, default: str = "") -> str:
        val = os.getenv(key)
        if val:
            return val.strip()
        sval = secret_map.get(key)
        if sval:
            return str(sval).strip()
        return default

    host = _get("SMTP_HOST", "smtp.gmail.com")
    port_raw = _get("SMTP_PORT", "587")
    user = _get("SMTP_USER", "")
    password = _get("SMTP_PASSWORD", "")
    sender = _get("SMTP_FROM", user)

    return {
        "host": host,
        "port": int(port_raw) if port_raw.isdigit() else 587,
        "user": user,
        "password": password,
        "sender": sender,
    }


def _send_otp_email_smtp(recipient: str, otp: str) -> None:
    cfg = _get_smtp_config()
    if not cfg["user"] or not cfg["password"]:
        raise RuntimeError(
            "SMTP is not configured. Set SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, "
            "and SMTP_FROM in .env or .streamlit/secrets.toml."
        )

    msg = EmailMessage()
    msg["Subject"] = "HackPreneurs – Password Reset OTP"
    msg["From"] = cfg["sender"]
    msg["To"] = recipient
    msg.set_content(
        f"Hello,\n\n"
        f"Your HackPreneurs password reset OTP is: {otp}\n\n"
        f"This code expires in {OTP_TTL_MINUTES} minutes. "
        f"If you did not request a password reset, please ignore this email.\n\n"
        f"— HackPreneurs Smart Retail Waste Management"
    )

    with smtplib.SMTP(cfg["host"], cfg["port"], timeout=15) as server:
        server.starttls()
        server.login(cfg["user"], cfg["password"])
        server.send_message(msg)


def request_password_reset(
    email: str,
    conn_factory: Callable[..., Any] | None = None,
    email_sender: Callable[[str, str], None] | None = None,
) -> tuple[bool, str]:
    """Generate an expiring 6-digit OTP in PostgreSQL and send it via SMTP."""
    clean_email = (email or "").strip().lower()
    err = validate_email(clean_email)
    if err:
        return False, err

    try:
        init_auth_tables(conn_factory)
        with get_pg_connection(conn_factory) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM users WHERE email = %s", (clean_email,))
                user = cur.fetchone()
    except Exception as exc:
        return False, f"Database connection error: {exc}"

    if user is None:
        return False, "No account found with that email address."

    otp = f"{secrets.randbelow(900000) + 100000}"
    otp_hash = _hash_token(f"{clean_email}:{otp}")
    now = _utcnow()
    expires = now + timedelta(minutes=OTP_TTL_MINUTES)

    sender_fn = email_sender or _send_otp_email_smtp
    try:
        sender_fn(clean_email, otp)
    except Exception as exc:
        return False, f"Could not send OTP email: {exc}"

    with get_pg_connection(conn_factory) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE password_resets SET used = TRUE WHERE email = %s AND used = FALSE",
                (clean_email,),
            )
            cur.execute(
                "INSERT INTO password_resets (email, otp_hash, expires_at, used, created_at) VALUES (%s, %s, %s, FALSE, %s)",
                (clean_email, otp_hash, expires, now),
            )
        conn.commit()

    return True, f"A 6-digit OTP has been sent to {clean_email} (expires in {OTP_TTL_MINUTES} minutes)."


def reset_password_with_otp(
    email: str,
    otp: str,
    new_password: str,
    confirm_password: str,
    conn_factory: Callable[..., Any] | None = None,
) -> tuple[bool, str]:
    """Verify OTP against PostgreSQL and update the user's password with bcrypt."""
    clean_email = (email or "").strip().lower()
    clean_otp = (otp or "").strip()

    if not clean_otp:
        return False, "Please enter the OTP code sent to your email."
    err = validate_password(new_password)
    if err:
        return False, err
    if new_password != confirm_password:
        return False, "Passwords do not match."

    otp_hash = _hash_token(f"{clean_email}:{clean_otp}")
    now = _utcnow()

    try:
        init_auth_tables(conn_factory)
        with get_pg_connection(conn_factory) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, expires_at, used
                    FROM password_resets
                    WHERE email = %s AND otp_hash = %s
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (clean_email, otp_hash),
                )
                row = cur.fetchone()
                if row is None or bool(row["used"]):
                    return False, "Invalid or already used OTP."
                exp = row["expires_at"]
                if isinstance(exp, str):
                    exp = datetime.fromisoformat(exp)
                if exp <= now:
                    return False, "This OTP has expired. Please request a new one."

                pw_hash = bcrypt.hashpw(new_password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
                cur.execute("UPDATE users SET password_hash = %s WHERE email = %s", (pw_hash, clean_email))
                cur.execute("UPDATE password_resets SET used = TRUE WHERE id = %s", (row["id"],))
                cur.execute(
                    "DELETE FROM auth_sessions WHERE user_id IN (SELECT id FROM users WHERE email = %s)",
                    (clean_email,),
                )
            conn.commit()
    except Exception as exc:
        return False, f"Database error during password reset: {exc}"

    return True, "Password updated successfully. Please sign in with your new password."
