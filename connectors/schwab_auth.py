from __future__ import annotations

import base64
import gzip
import json
import os
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

from connectors.config import env, env_file_path


TOKEN_URL = "https://api.schwabapi.com/v1/oauth/token"
REQUEST_TIMEOUT_SECONDS = 10
REFRESH_RETRY_SECONDS = 30
INVALID_GRANT_RETRY_SECONDS = 300

_refresh_failures: dict[str, tuple[float, str]] = {}

PROFILE_KEYS = {
    "market": {
        "app_key": "SCHWAB_MARKET_DATA_APP_KEY",
        "app_secret": "SCHWAB_MARKET_DATA_APP_SECRET",
        "access_token": "SCHWAB_MARKET_DATA_ACCESS_TOKEN",
        "refresh_token": "SCHWAB_MARKET_DATA_REFRESH_TOKEN",
    },
    "trading": {
        "app_key": "SCHWAB_TRADING_APP_KEY",
        "app_secret": "SCHWAB_TRADING_APP_SECRET",
        "access_token": "SCHWAB_TRADING_ACCESS_TOKEN",
        "refresh_token": "SCHWAB_TRADING_REFRESH_TOKEN",
    },
}


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    body = exc.read()
    if body[:2] == b"\x1f\x8b":
        try:
            body = gzip.decompress(body)
        except OSError:
            pass
    text = body.decode("utf-8", errors="replace")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return text
    return str(
        payload.get("error_description")
        or payload.get("message")
        or payload.get("error")
        or payload
    )


def profile_token(profile: str) -> str:
    keys = PROFILE_KEYS[profile]
    return env(keys["access_token"]) or env("SCHWAB_ACCESS_TOKEN")


def _atomic_env_write(env_path: Path, content: str) -> None:
    backup_path = env_path.with_name(f"{env_path.name}.oauth-backup")
    shutil.copy2(env_path, backup_path)
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=env_path.parent, prefix=f".{env_path.name}.", delete=False
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(content)
        os.replace(temp_path, env_path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _cached_refresh_error(profile: str) -> str:
    failure = _refresh_failures.get(profile)
    if not failure:
        return ""
    retry_at, message = failure
    if time.monotonic() >= retry_at:
        _refresh_failures.pop(profile, None)
        return ""
    return message


def update_env_file(values: dict[str, str], path: str | Path | None = None) -> None:
    env_path = Path(path) if path is not None else env_file_path()
    if not env_path.exists():
        raise RuntimeError(".env not found.")
    lines = env_path.read_text(encoding="utf-8").splitlines()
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
    _atomic_env_write(env_path, "\n".join(out) + "\n")
    for key, value in values.items():
        os.environ[key] = value


def refresh_profile_token(profile: str) -> str:
    cached_error = _cached_refresh_error(profile)
    if cached_error:
        raise RuntimeError(cached_error)

    keys = PROFILE_KEYS[profile]
    app_key = env(keys["app_key"]) or env("SCHWAB_APP_KEY")
    app_secret = env(keys["app_secret"]) or env("SCHWAB_APP_SECRET")
    refresh_token = env(keys["refresh_token"]) or env("SCHWAB_REFRESH_TOKEN")
    if not app_key or not app_secret or not refresh_token:
        raise RuntimeError(f"Schwab {profile} refresh is not configured.")

    raw = f"{app_key}:{app_secret}".encode("utf-8")
    headers = {
        "Authorization": "Basic " + base64.b64encode(raw).decode("ascii"),
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
        "Accept-Encoding": "identity",
    }
    body = urllib.parse.urlencode({"grant_type": "refresh_token", "refresh_token": refresh_token}).encode("utf-8")
    request = urllib.request.Request(TOKEN_URL, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = _http_error_detail(exc)
        retry_seconds = REFRESH_RETRY_SECONDS
        if "invalid_grant" in detail or "Refresh token is invalid" in detail:
            detail = "Refresh token is invalid, expired, or revoked. Re-run Schwab OAuth authorization."
            retry_seconds = INVALID_GRANT_RETRY_SECONDS
        message = f"Schwab {profile} token refresh failed: HTTP {exc.code}. {detail}"
        _refresh_failures[profile] = (time.monotonic() + retry_seconds, message)
        raise RuntimeError(message) from exc

    access_token = payload.get("access_token")
    if not access_token:
        raise RuntimeError(f"Schwab {profile} refresh did not return access_token.")
    updates = {keys["access_token"]: access_token}
    if payload.get("refresh_token"):
        updates[keys["refresh_token"]] = payload["refresh_token"]
    if profile == "market":
        updates["SCHWAB_ACCESS_TOKEN"] = access_token
        if payload.get("refresh_token"):
            updates["SCHWAB_REFRESH_TOKEN"] = payload["refresh_token"]
    update_env_file(updates)
    _refresh_failures.pop(profile, None)
    return access_token


def schwab_read_json(url: str, profile: str, method: str = "GET", data: bytes | None = None, extra_headers: dict[str, str] | None = None) -> dict | list:
    cached_error = _cached_refresh_error(profile)
    if cached_error:
        raise RuntimeError(cached_error)
    token = profile_token(profile)
    if not token:
        raise RuntimeError(f"Schwab {profile} access token is not configured.")
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            raw = response.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        if exc.code not in {401, 403}:
            detail = _http_error_detail(exc)
            raise RuntimeError(f"Schwab request failed: HTTP {exc.code}. {detail}") from exc
        token = refresh_profile_token(profile)
        headers["Authorization"] = f"Bearer {token}"
        retry = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(retry, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            raw = response.read().decode("utf-8")
            return json.loads(raw) if raw else {}
