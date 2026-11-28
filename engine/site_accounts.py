from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore
from uuid import uuid4


SESSION_SECONDS = 7 * 24 * 60 * 60
ATTEMPT_WINDOW = 15 * 60
MAX_ATTEMPTS = 12
EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")
HASH_SLOTS = BoundedSemaphore(4)


@dataclass(frozen=True)
class SiteAccount:
    id: str
    email: str
    is_admin: bool


class AccountInputError(ValueError):
    pass


class AccountRateLimit(ValueError):
    pass


def normalize_email(value: str) -> str:
    return value.strip().casefold()


def password_digest(password: str, salt: bytes) -> bytes:
    with HASH_SLOTS:
        return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=3, maxmem=64 * 1024 * 1024)


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class SiteAccounts:
    def __init__(self, path: Path):
        self.path = path

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS accounts (
                    id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL,
                    salt BLOB NOT NULL, password_hash BLOB NOT NULL,
                    is_admin INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY, account_id TEXT NOT NULL REFERENCES accounts(id),
                    expires_at INTEGER NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS accounts_owner ON accounts(is_admin) WHERE is_admin = 1;
                CREATE TABLE IF NOT EXISTS auth_attempts (
                    client TEXT NOT NULL, attempted_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS auth_attempts_client ON auth_attempts(client);
            """)
        if os.name != "nt":
            self.path.chmod(0o600)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def record_attempt(self, client: str) -> None:
        now = int(time.time())
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM auth_attempts WHERE attempted_at < ?", (now - ATTEMPT_WINDOW,))
            count = db.execute("SELECT count(*) FROM auth_attempts WHERE client = ?", (client,)).fetchone()[0]
            if count >= MAX_ATTEMPTS:
                raise AccountRateLimit
            db.execute("INSERT INTO auth_attempts VALUES (?, ?)", (client, now))

    def register(self, email: str, password: str, *, is_admin: bool = False) -> SiteAccount:
        email = normalize_email(email)
        if len(email) > 254 or not EMAIL.fullmatch(email) or not email.isprintable():
            raise AccountInputError("email")
        if not 12 <= len(password) <= 128:
            raise AccountInputError("password")
        account = SiteAccount(uuid4().hex, email, is_admin)
        salt = secrets.token_bytes(16)
        digest = password_digest(password, salt)
        with self.connect() as db:
            try:
                db.execute(
                    "INSERT INTO accounts VALUES (?, ?, ?, ?, ?)",
                    (account.id, email, salt, digest, int(is_admin)),
                )
            except sqlite3.IntegrityError:
                if is_admin:
                    raise AccountInputError("admin_unavailable") from None
                raise AccountInputError("unavailable") from None
        return account

    def authenticate(self, email: str, password: str) -> SiteAccount | None:
        if len(email) > 254 or len(password) > 128:
            return None
        with self.connect() as db:
            row = db.execute("SELECT * FROM accounts WHERE email = ?", (normalize_email(email),)).fetchone()
        digest = password_digest(password, row["salt"] if row else bytes(16))
        expected = row["password_hash"] if row else bytes(len(digest))
        if not hmac.compare_digest(digest, expected) or row is None:
            return None
        return SiteAccount(row["id"], row["email"], bool(row["is_admin"]))

    def start_session(self, account: SiteAccount, previous_token: str = "") -> str:
        token = secrets.token_urlsafe(32)
        now = int(time.time())
        with self.connect() as db:
            db.execute("DELETE FROM sessions WHERE expires_at <= ? OR token_hash = ?", (now, token_digest(previous_token)))
            db.execute("INSERT INTO sessions VALUES (?, ?, ?)", (token_digest(token), account.id, now + SESSION_SECONDS))
        return token

    def current(self, token: str) -> SiteAccount | None:
        if len(token) != 43 or not self.path.exists():
            return None
        with self.connect() as db:
            row = db.execute(
                "SELECT accounts.id, email, is_admin FROM sessions JOIN accounts ON accounts.id = sessions.account_id "
                "WHERE token_hash = ? AND expires_at > ?",
                (token_digest(token), int(time.time())),
            ).fetchone()
        return SiteAccount(row["id"], row["email"], bool(row["is_admin"])) if row else None

    def end_session(self, token: str) -> None:
        if len(token) == 43 and self.path.exists():
            with self.connect() as db:
                db.execute("DELETE FROM sessions WHERE token_hash = ?", (token_digest(token),))


SITE_ACCOUNTS = SiteAccounts(Path("data/site_accounts.sqlite3"))
