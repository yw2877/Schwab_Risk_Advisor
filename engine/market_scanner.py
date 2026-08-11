from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


SCAN_CACHE_FILE = Path("data/market_scan_cache.csv")
SCAN_STATE_FILE = Path("data/market_scan_state.json")
SCAN_LOCK_FILE = Path("data/market_scan_worker.lock")
_CACHE_LOCK = threading.RLock()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def acquire_scan_worker_lock(max_age_seconds: float = 3_600.0) -> bool:
    SCAN_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    if SCAN_LOCK_FILE.exists():
        try:
            age = _utc_now().timestamp() - SCAN_LOCK_FILE.stat().st_mtime
        except OSError:
            age = 0.0
        if age <= max_age_seconds:
            return False
        try:
            SCAN_LOCK_FILE.unlink()
        except OSError:
            return False
    payload = json.dumps({"pid": os.getpid(), "created_at": _utc_now().isoformat(timespec="seconds")})
    try:
        descriptor = os.open(SCAN_LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    try:
        os.write(descriptor, payload.encode("utf-8"))
    finally:
        os.close(descriptor)
    return True


def release_scan_worker_lock() -> None:
    try:
        SCAN_LOCK_FILE.unlink(missing_ok=True)
    except OSError:
        pass


def _empty_cache() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "symbol",
            "selected_side",
            "score",
            "long_score",
            "short_score",
            "agent_agreement",
            "risk_penalty",
            "evolved_score",
            "evolved_decision",
            "best_agent",
            "rationale",
            "news_score",
            "ensemble_probability",
            "latest_price",
            "market_source",
            "scanned_at",
        ]
    )


def read_scan_cache() -> pd.DataFrame:
    with _CACHE_LOCK:
        if not SCAN_CACHE_FILE.exists():
            return _empty_cache()
        try:
            frame = pd.read_csv(SCAN_CACHE_FILE)
        except Exception:
            return _empty_cache()
    for column in [
        "score",
        "long_score",
        "short_score",
        "agent_agreement",
        "risk_penalty",
        "evolved_score",
        "news_score",
        "ensemble_probability",
        "latest_price",
    ]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def merge_scan_cache(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty or "symbol" not in rows.columns:
        return read_scan_cache()
    incoming = rows.copy()
    incoming["symbol"] = incoming["symbol"].astype(str).str.upper()
    if "scanned_at" not in incoming.columns:
        incoming["scanned_at"] = _utc_now().isoformat(timespec="seconds")
    current = read_scan_cache()
    combined = incoming.copy() if current.empty else pd.concat([current, incoming], ignore_index=True, sort=False)
    combined = combined.dropna(subset=["symbol"])
    combined = combined.sort_values("scanned_at").drop_duplicates("symbol", keep="last")
    SCAN_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _CACHE_LOCK:
        combined.to_csv(SCAN_CACHE_FILE, index=False)
    return combined.reset_index(drop=True)


def fresh_scan_cache(max_age_hours: float = 24.0, symbols: list[str] | None = None) -> pd.DataFrame:
    frame = read_scan_cache()
    if frame.empty:
        return frame
    timestamps = pd.to_datetime(frame.get("scanned_at"), utc=True, errors="coerce")
    cutoff = pd.Timestamp(_utc_now()) - pd.Timedelta(hours=max(0.25, float(max_age_hours)))
    frame = frame[timestamps >= cutoff].copy()
    if symbols is not None:
        allowed = {str(symbol).upper() for symbol in symbols}
        frame = frame[frame["symbol"].astype(str).str.upper().isin(allowed)]
    return frame.sort_values("score", ascending=False, na_position="last").reset_index(drop=True)


def read_scan_state() -> dict:
    with _CACHE_LOCK:
        if not SCAN_STATE_FILE.exists():
            return {
                "cursor": 0,
                "cycle": 0,
                "running": False,
                "last_batch_at": "",
                "last_batch_size": 0,
                "last_success_count": 0,
                "last_error_count": 0,
                "last_message": "Background market scanner has not run yet.",
            }
        try:
            return json.loads(SCAN_STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {"cursor": 0, "cycle": 0, "running": False, "last_message": "Scan state was reset after an unreadable state file."}


def write_scan_state(**updates) -> dict:
    state = read_scan_state()
    state.update(updates)
    SCAN_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _CACHE_LOCK:
        SCAN_STATE_FILE.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    return state


def next_scan_batch(symbols: list[str], batch_size: int) -> tuple[list[str], dict]:
    unique = list(dict.fromkeys(str(symbol).upper() for symbol in symbols if str(symbol).strip()))
    if not unique:
        return [], write_scan_state(cursor=0, last_message="No symbols are available for scanning.")
    state = read_scan_state()
    cursor = int(state.get("cursor", 0) or 0) % len(unique)
    size = max(1, min(int(batch_size), len(unique)))
    batch = [unique[(cursor + offset) % len(unique)] for offset in range(size)]
    next_cursor = (cursor + size) % len(unique)
    cycle = int(state.get("cycle", 0) or 0) + (1 if next_cursor <= cursor else 0)
    state = write_scan_state(
        cursor=next_cursor,
        cycle=cycle,
        universe_size=len(unique),
        last_batch_size=len(batch),
    )
    return batch, state


def scan_cache_status(universe_size: int, max_age_hours: float = 24.0) -> dict:
    cache = read_scan_cache()
    fresh = fresh_scan_cache(max_age_hours=max_age_hours)
    state = read_scan_state()
    cached_count = int(cache["symbol"].nunique()) if not cache.empty else 0
    fresh_count = int(fresh["symbol"].nunique()) if not fresh.empty else 0
    universe_size = max(0, int(universe_size))
    return {
        **state,
        "cached_count": cached_count,
        "fresh_count": fresh_count,
        "coverage_pct": (cached_count / universe_size * 100.0) if universe_size else 0.0,
        "fresh_coverage_pct": (fresh_count / universe_size * 100.0) if universe_size else 0.0,
    }
