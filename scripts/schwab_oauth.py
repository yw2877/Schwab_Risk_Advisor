from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from connectors.config import env, load_dotenv  # noqa: E402


AUTH_URL = "https://api.schwabapi.com/v1/oauth/authorize"
TOKEN_URL = "https://api.schwabapi.com/v1/oauth/token"
ACCOUNT_NUMBERS_URL = "https://api.schwabapi.com/trader/v1/accounts/accountNumbers"
ENV_PATH = ROOT / ".env"


PROFILE_KEYS = {
    "default": {
        "app_key": "SCHWAB_APP_KEY",
        "app_secret": "SCHWAB_APP_SECRET",
        "access_token": "SCHWAB_ACCESS_TOKEN",
        "refresh_token": "SCHWAB_REFRESH_TOKEN",
        "account_hash": "SCHWAB_ACCOUNT_HASH",
    },
    "market": {
        "app_key": "SCHWAB_MARKET_DATA_APP_KEY",
        "app_secret": "SCHWAB_MARKET_DATA_APP_SECRET",
        "access_token": "SCHWAB_MARKET_DATA_ACCESS_TOKEN",
        "refresh_token": "SCHWAB_MARKET_DATA_REFRESH_TOKEN",
        "account_hash": "",
    },
    "trading": {
        "app_key": "SCHWAB_TRADING_APP_KEY",
        "app_secret": "SCHWAB_TRADING_APP_SECRET",
        "access_token": "SCHWAB_TRADING_ACCESS_TOKEN",
        "refresh_token": "SCHWAB_TRADING_REFRESH_TOKEN",
        "account_hash": "SCHWAB_ACCOUNT_HASH",
    },
}


def profile_keys(profile: str) -> dict[str, str]:
    if profile not in PROFILE_KEYS:
        raise SystemExit(f"Unknown profile: {profile}")
    return PROFILE_KEYS[profile]


def require_env(name: str) -> str:
    value = env(name)
    if not value:
        raise SystemExit(f"{name} is missing in .env")
    return value


def require_profile_env(keys: dict[str, str], field: str, fallback_field: str | None = None) -> str:
    key = keys[field]
    value = env(key)
    if not value and fallback_field:
        fallback_key = PROFILE_KEYS["default"][fallback_field]
        value = env(fallback_key)
        key = fallback_key
    if not value:
        raise SystemExit(f"{key} is missing in .env")
    return value


def auth_headers(keys: dict[str, str]) -> dict[str, str]:
    app_key = require_profile_env(keys, "app_key", "app_key")
    app_secret = require_profile_env(keys, "app_secret", "app_secret")
    raw = f"{app_key}:{app_secret}".encode("utf-8")
    return {
        "Authorization": "Basic " + base64.b64encode(raw).decode("ascii"),
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
        "Accept-Encoding": "identity",
    }


def http_error_detail(exc: urllib.error.HTTPError) -> str:
    body = exc.read()
    if body[:2] == b"\x1f\x8b" or str(exc.headers.get("Content-Encoding") or "").lower() == "gzip":
        try:
            body = gzip.decompress(body)
        except OSError:
            pass
    text = body.decode("utf-8", errors="replace").strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return text or "Schwab returned an empty error response."
    if not isinstance(payload, dict):
        return str(payload)
    return str(payload.get("error_description") or payload.get("message") or payload.get("error") or payload)


def build_auth_url(keys: dict[str, str]) -> str:
    app_key = require_profile_env(keys, "app_key", "app_key")
    redirect_uri = require_env("SCHWAB_REDIRECT_URI")
    return AUTH_URL + "?" + urllib.parse.urlencode(
        {
            "response_type": "code",
            "client_id": app_key,
            "redirect_uri": redirect_uri,
        }
    )


def extract_code(value: str) -> str:
    value = value.strip().strip('"').strip("'")
    if value.startswith("http://") or value.startswith("https://"):
        parsed = urllib.parse.urlparse(value)
        params = urllib.parse.parse_qs(parsed.query)
        code_values = params.get("code")
        if not code_values:
            raise SystemExit("No code= parameter found in the redirected URL.")
        return code_values[0]
    return value


def post_token(form: dict[str, str], keys: dict[str, str]) -> dict:
    data = urllib.parse.urlencode(form).encode("utf-8")
    request = urllib.request.Request(TOKEN_URL, data=data, headers=auth_headers(keys), method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = http_error_detail(exc)
        if exc.code == 400 and "invalid_grant" in detail.lower():
            detail += " Generate a new authorization URL and exchange its callback immediately; authorization codes are single-use and short-lived."
        raise SystemExit(f"Schwab token request failed: HTTP {exc.code}. {detail}") from exc
    except Exception as exc:
        raise SystemExit(f"Schwab token request failed: {exc}") from exc


def exchange_code(code_or_url: str, keys: dict[str, str]) -> dict:
    code = extract_code(code_or_url)
    return post_token(
        {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": require_env("SCHWAB_REDIRECT_URI"),
        },
        keys,
    )


def refresh_access_token(keys: dict[str, str], refresh_token: str | None = None) -> dict:
    token = refresh_token or require_profile_env(keys, "refresh_token", "refresh_token")
    return post_token({"grant_type": "refresh_token", "refresh_token": token}, keys)


def fetch_account_hash(keys: dict[str, str], access_token: str | None = None) -> str:
    token = access_token or require_profile_env(keys, "access_token", "access_token")
    request = urllib.request.Request(
        ACCOUNT_NUMBERS_URL,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise SystemExit(
            "Could not fetch account hash. This usually means this app only has Market Data Production; "
            "Accounts and Trading Production is required for account hash, positions, and orders. "
            f"Schwab response: {exc}"
        ) from exc
    if not payload:
        raise SystemExit("Schwab returned no accounts.")
    first = payload[0]
    account_hash = first.get("hashValue") or first.get("accountHash")
    if not account_hash:
        raise SystemExit("Schwab account response did not contain hashValue.")
    return str(account_hash)


def update_env(values: dict[str, str]) -> None:
    if not ENV_PATH.exists():
        raise SystemExit(".env not found.")
    lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
    seen = set()
    out = []
    for line in lines:
        if "=" not in line or line.strip().startswith("#"):
            out.append(line)
            continue
        key, _ = line.split("=", 1)
        key = key.strip()
        if key in values:
            out.append(f"{key}={values[key]}")
            seen.add(key)
        else:
            out.append(line)
    for key, value in values.items():
        if key not in seen:
            out.append(f"{key}={value}")
    backup_path = ENV_PATH.with_name(f"{ENV_PATH.name}.oauth-backup")
    temp_path = ENV_PATH.with_name(f".{ENV_PATH.name}.{os.getpid()}.tmp")
    shutil.copy2(ENV_PATH, backup_path)
    try:
        temp_path.write_text("\n".join(out) + "\n", encoding="utf-8")
        os.replace(temp_path, ENV_PATH)
    finally:
        temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Schwab OAuth helper for local development.")
    parser.add_argument(
        "--profile",
        choices=["default", "market", "trading"],
        default="default",
        help="Which Schwab app/token group to use.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("auth-url", help="Print the Schwab login URL.")
    exchange = sub.add_parser("exchange", help="Exchange redirected URL or code for tokens and update .env.")
    exchange.add_argument("code_or_url", help="The final redirected URL, or the raw code value.")
    sub.add_parser("refresh", help="Refresh access token using SCHWAB_REFRESH_TOKEN and update .env.")
    sub.add_parser("account-hash", help="Fetch account hash and update .env. Requires Accounts and Trading Production.")
    args = parser.parse_args()

    load_dotenv(ENV_PATH)
    keys = profile_keys(args.profile)

    if args.command == "auth-url":
        print(build_auth_url(keys))
        return

    if args.command == "exchange":
        tokens = exchange_code(args.code_or_url, keys)
        updates = {}
        if tokens.get("access_token"):
            updates[keys["access_token"]] = tokens["access_token"]
        if tokens.get("refresh_token"):
            updates[keys["refresh_token"]] = tokens["refresh_token"]
        if args.profile in {"market", "trading"}:
            if tokens.get("access_token"):
                updates[PROFILE_KEYS["default"]["access_token"]] = tokens["access_token"]
            if tokens.get("refresh_token"):
                updates[PROFILE_KEYS["default"]["refresh_token"]] = tokens["refresh_token"]
        update_env(updates)
        print(f"Updated .env with Schwab {args.profile} access/refresh token.")
        return

    if args.command == "refresh":
        tokens = refresh_access_token(keys)
        updates = {}
        if tokens.get("access_token"):
            updates[keys["access_token"]] = tokens["access_token"]
        if tokens.get("refresh_token"):
            updates[keys["refresh_token"]] = tokens["refresh_token"]
        if args.profile in {"market", "trading"}:
            if tokens.get("access_token"):
                updates[PROFILE_KEYS["default"]["access_token"]] = tokens["access_token"]
            if tokens.get("refresh_token"):
                updates[PROFILE_KEYS["default"]["refresh_token"]] = tokens["refresh_token"]
        update_env(updates)
        print(f"Updated .env with refreshed Schwab {args.profile} token.")
        return

    if args.command == "account-hash":
        account_hash = fetch_account_hash(keys)
        account_hash_key = keys["account_hash"] or PROFILE_KEYS["default"]["account_hash"]
        update_env({account_hash_key: account_hash})
        print("Updated .env with Schwab account hash.")


if __name__ == "__main__":
    main()
