from __future__ import annotations

import json
import os
import hashlib
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


SCAN_CACHE_FILE = Path("data/market_scan_cache.csv")
SCAN_STATE_FILE = Path("data/market_scan_state.json")
SCAN_LOCK_FILE = Path("data/market_scan_worker.lock")
FULL_MARKET_SCREEN_FILE = Path("data/full_market_screen.csv")
FULL_MARKET_SCREEN_STATE_FILE = Path("data/full_market_screen_state.json")
_CACHE_LOCK = threading.RLock()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp_path.write_text(content, encoding="utf-8")
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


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
            "news_headlines",
            "news_keywords",
            "news_count",
            "ensemble_probability",
            "atr_pct",
            "volatility",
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
        "news_count",
        "ensemble_probability",
        "atr_pct",
        "volatility",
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
    with _CACHE_LOCK:
        _atomic_write_text(SCAN_STATE_FILE, json.dumps(state, indent=2, sort_keys=True))
    return state


def _empty_full_market_screen() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "symbol",
            "quote_available",
            "screen_status",
            "asset_main_type",
            "asset_sub_type",
            "description",
            "exchange",
            "exchange_name",
            "is_shortable",
            "is_hard_to_borrow",
            "price",
            "close_price",
            "bid",
            "ask",
            "spread_pct",
            "net_percent_change",
            "total_volume",
            "avg_10d_volume",
            "dollar_volume",
            "volume_ratio",
            "fast_screen_score",
            "fast_direction",
            "quote_time",
            "security_status",
            "realtime",
            "screened_at",
        ]
    )


def _coerce_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.fillna(False).astype(str).str.lower().isin({"true", "1", "yes", "y"})


def score_full_market_screen(frame: pd.DataFrame) -> pd.DataFrame:
    """Add inexpensive, cross-sectional ranking fields to every listed symbol."""
    if frame.empty or "symbol" not in frame.columns:
        return _empty_full_market_screen()
    out = frame.copy()
    out["symbol"] = out["symbol"].astype(str).str.upper()
    for column in [
        "price",
        "close_price",
        "bid",
        "ask",
        "spread_pct",
        "net_percent_change",
        "total_volume",
        "avg_10d_volume",
        "dollar_volume",
    ]:
        if column not in out.columns:
            out[column] = pd.NA
        out[column] = pd.to_numeric(out[column], errors="coerce")
    if "quote_available" not in out.columns:
        out["quote_available"] = out["price"].gt(0)
    out["quote_available"] = _coerce_bool(out["quote_available"])
    if "is_shortable" not in out.columns:
        out["is_shortable"] = False
    out["is_shortable"] = _coerce_bool(out["is_shortable"])
    out["volume_ratio"] = (
        out["total_volume"].fillna(0.0)
        / out["avg_10d_volume"].replace(0, pd.NA)
    ).replace([float("inf"), -float("inf")], pd.NA)

    valid = out["quote_available"] & out["price"].gt(0)

    def percentile(values: pd.Series) -> pd.Series:
        ranked = values.where(valid).rank(pct=True, method="average")
        return ranked.fillna(0.0)

    liquidity = percentile(out["dollar_volume"].clip(lower=0).map(lambda value: float(value) if pd.notna(value) else value))
    movement = percentile(out["net_percent_change"].abs())
    volume_surge = percentile(out["volume_ratio"].clip(lower=0, upper=10))
    spread_quality = 1.0 - percentile(out["spread_pct"].clip(lower=0, upper=0.25))
    spread_quality = spread_quality.where(valid, 0.0)
    out["fast_screen_score"] = (
        liquidity * 0.42
        + movement * 0.24
        + volume_surge * 0.20
        + spread_quality * 0.10
        + out["is_shortable"].astype(float) * 0.04
    ).clip(0.0, 1.0)
    out["fast_direction"] = "NEUTRAL"
    out.loc[valid & out["net_percent_change"].fillna(0.0).gt(0), "fast_direction"] = "LONG"
    out.loc[valid & out["net_percent_change"].fillna(0.0).lt(0), "fast_direction"] = "SHORT"
    for column in _empty_full_market_screen().columns:
        if column not in out.columns:
            out[column] = pd.NA
    return out[_empty_full_market_screen().columns].drop_duplicates("symbol", keep="last").reset_index(drop=True)


def read_full_market_screen() -> pd.DataFrame:
    with _CACHE_LOCK:
        if not FULL_MARKET_SCREEN_FILE.exists():
            return _empty_full_market_screen()
        try:
            frame = pd.read_csv(FULL_MARKET_SCREEN_FILE)
        except Exception:
            return _empty_full_market_screen()
    return score_full_market_screen(frame)


def write_full_market_screen(
    frame: pd.DataFrame,
    universe_size: int,
    request_errors: list[str] | None = None,
) -> pd.DataFrame:
    scored = score_full_market_screen(frame)
    if scored.empty:
        raise ValueError("The full-market screen did not return any symbols.")
    available_count = int(scored["quote_available"].sum())
    screened_at = _utc_now().isoformat(timespec="seconds")
    temp_path = FULL_MARKET_SCREEN_FILE.with_name(
        f".{FULL_MARKET_SCREEN_FILE.name}.{os.getpid()}.tmp"
    )
    FULL_MARKET_SCREEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        scored.to_csv(temp_path, index=False)
        os.replace(temp_path, FULL_MARKET_SCREEN_FILE)
    finally:
        temp_path.unlink(missing_ok=True)
    state = {
        "screened_at": screened_at,
        "universe_size": int(universe_size),
        "row_count": int(scored["symbol"].nunique()),
        "available_count": available_count,
        "unavailable_count": max(0, int(universe_size) - available_count),
        "request_error_count": len(request_errors or []),
        "request_errors": list(request_errors or [])[:8],
        "complete": int(scored["symbol"].nunique()) >= int(universe_size),
    }
    with _CACHE_LOCK:
        _atomic_write_text(FULL_MARKET_SCREEN_STATE_FILE, json.dumps(state, indent=2, sort_keys=True))
    return scored


def read_full_market_screen_state() -> dict:
    with _CACHE_LOCK:
        if not FULL_MARKET_SCREEN_STATE_FILE.exists():
            return {
                "screened_at": "",
                "universe_size": 0,
                "row_count": 0,
                "available_count": 0,
                "unavailable_count": 0,
                "request_error_count": 0,
                "complete": False,
            }
        try:
            return json.loads(FULL_MARKET_SCREEN_STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {"screened_at": "", "complete": False, "row_count": 0, "available_count": 0}


def full_market_screen_status(universe_size: int, max_age_seconds: float = 300.0) -> dict:
    state = read_full_market_screen_state()
    screened_at = pd.to_datetime(state.get("screened_at"), utc=True, errors="coerce")
    age_seconds = None
    if pd.notna(screened_at):
        age_seconds = max(0.0, (_utc_now() - screened_at.to_pydatetime()).total_seconds())
    return {
        **state,
        "universe_size": max(int(universe_size), int(state.get("universe_size", 0) or 0)),
        "age_seconds": age_seconds,
        "fresh": age_seconds is not None and age_seconds <= max(30.0, float(max_age_seconds)),
    }


def select_deep_scan_batch(
    screen: pd.DataFrame,
    cache: pd.DataFrame,
    batch_size: int,
    pinned_symbols: list[str] | None = None,
    refresh_hours: float = 6.0,
) -> tuple[list[str], dict]:
    """Pick deep-analysis names from the complete market screen.

    Event/liquidity leaders receive priority, while a rotating exploration
    slice guarantees that quiet, small, and non-mainstream symbols are not
    permanently excluded.
    """
    if screen.empty or "symbol" not in screen.columns:
        return [], {"deep_cursor": 0, "deep_cycle": 0, "eligible_count": 0}
    ranked = score_full_market_screen(screen)
    ranked = ranked[ranked["quote_available"] & ranked["price"].gt(0)].copy()
    if ranked.empty:
        return [], {"deep_cursor": 0, "deep_cycle": 0, "eligible_count": 0}
    size = max(1, min(int(batch_size), len(ranked)))
    now = pd.Timestamp(_utc_now())
    cache_times: dict[str, pd.Timestamp] = {}
    if not cache.empty and "symbol" in cache.columns and "scanned_at" in cache.columns:
        cache_copy = cache[["symbol", "scanned_at"]].copy()
        cache_copy["symbol"] = cache_copy["symbol"].astype(str).str.upper()
        cache_copy["scanned_at"] = pd.to_datetime(cache_copy["scanned_at"], utc=True, errors="coerce")
        cache_times = dict(zip(cache_copy["symbol"], cache_copy["scanned_at"]))
    cutoff = now - pd.Timedelta(hours=max(0.25, float(refresh_hours)))
    ranked["needs_refresh"] = ranked["symbol"].map(
        lambda symbol: symbol not in cache_times
        or pd.isna(cache_times[symbol])
        or cache_times[symbol] < cutoff
    )
    stale = ranked[ranked["needs_refresh"]].copy()
    candidate_pool = stale if len(stale) >= size else ranked
    selected: list[str] = []

    def add_symbols(values, limit: int | None = None) -> None:
        added = 0
        for value in values:
            symbol = str(value or "").upper()
            if symbol and symbol in set(ranked["symbol"]) and symbol not in selected:
                selected.append(symbol)
                added += 1
                if len(selected) >= size or (limit is not None and added >= limit):
                    break

    add_symbols(pinned_symbols or [], limit=max(1, size // 5))
    event_quota = max(1, int(size * 0.60))
    ranking_orders = [
        candidate_pool.sort_values("fast_screen_score", ascending=False)["symbol"],
        candidate_pool.sort_values("dollar_volume", ascending=False, na_position="last")["symbol"],
        candidate_pool.sort_values("net_percent_change", ascending=False, na_position="last")["symbol"],
        candidate_pool.sort_values("net_percent_change", ascending=True, na_position="last")["symbol"],
        candidate_pool.assign(_move=candidate_pool["net_percent_change"].abs()).sort_values("_move", ascending=False)["symbol"],
        candidate_pool.sort_values("volume_ratio", ascending=False, na_position="last")["symbol"],
    ]
    order_positions = [0] * len(ranking_orders)
    while len(selected) < min(size, event_quota):
        before = len(selected)
        for index, order in enumerate(ranking_orders):
            values = order.tolist()
            while order_positions[index] < len(values):
                value = values[order_positions[index]]
                order_positions[index] += 1
                add_symbols([value], limit=1)
                if len(selected) > before:
                    break
            if len(selected) >= min(size, event_quota):
                break
        if len(selected) == before:
            break

    state = read_scan_state()
    exploration = sorted(
        candidate_pool["symbol"].astype(str).tolist(),
        key=lambda symbol: hashlib.sha1(symbol.encode("utf-8")).hexdigest(),
    )
    cursor = int(state.get("deep_cursor", 0) or 0) % max(1, len(exploration))
    offset = 0
    while len(selected) < size and offset < len(exploration):
        add_symbols([exploration[(cursor + offset) % len(exploration)]], limit=1)
        offset += 1
    next_cursor = (cursor + offset) % max(1, len(exploration))
    deep_cycle = int(state.get("deep_cycle", 0) or 0) + (1 if exploration and next_cursor <= cursor and offset else 0)
    if len(selected) < size:
        add_symbols(ranked.sort_values("fast_screen_score", ascending=False)["symbol"])
    return selected[:size], {
        "deep_cursor": next_cursor,
        "deep_cycle": deep_cycle,
        "eligible_count": int(len(ranked)),
        "stale_deep_count": int(len(stale)),
    }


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
