from __future__ import annotations

import json
import threading
import time
from io import StringIO
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from .config import configured, env
from .fmp import fetch_intraday_chart
from .realtime_market import get_market_data_hub, regular_market_open
from .schwab_auth import schwab_read_json


@dataclass
class MarketResult:
    data: pd.DataFrame
    source: str
    interval: str
    status: list[dict[str, str]]


@dataclass
class _CandleCacheEntry:
    result: MarketResult
    fetched_at: float


_CANDLE_CACHE: dict[tuple[str, int, str], _CandleCacheEntry] = {}
_CANDLE_CACHE_LOCK = threading.RLock()


def _copy_result(result: MarketResult) -> MarketResult:
    return MarketResult(result.data.copy(), result.source, result.interval, [dict(item) for item in result.status])


def _overlay_forming_candle(result: MarketResult, symbol: str, interval: str) -> MarketResult:
    snapshot = get_market_data_hub().snapshot(symbol, require_live=True)
    if not snapshot or not regular_market_open() or result.data.empty:
        return result
    frequency = {"minute": "min", "hour": "h", "daily": "D"}.get(interval)
    if not frequency:
        return result
    bucket = pd.Timestamp.fromtimestamp(snapshot.event_time, tz="UTC").tz_localize(None).floor(frequency)
    frame = result.data.copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    matches = frame.index[frame["Date"].dt.floor(frequency).eq(bucket)].tolist()
    price = float(snapshot.price)
    if matches:
        index = matches[-1]
        frame.loc[index, "High"] = max(float(frame.loc[index, "High"]), price)
        frame.loc[index, "Low"] = min(float(frame.loc[index, "Low"]), price)
        frame.loc[index, "Close"] = price
    else:
        frame = pd.concat(
            [
                frame,
                pd.DataFrame(
                    [{"Date": bucket, "Open": price, "High": price, "Low": price, "Close": price, "Volume": 0.0}]
                ),
            ],
            ignore_index=True,
        )
    frame = frame.sort_values("Date").reset_index(drop=True)
    updated = MarketResult(frame, result.source, result.interval, [dict(item) for item in result.status])
    updated.status.append({"provider": "Realtime forming candle", "status": f"updated from {snapshot.source}"})
    return updated


def _candle_refresh_seconds(interval: str) -> float:
    if interval == "minute":
        return 10.0
    if interval == "hour":
        return 60.0
    return 300.0


def clear_market_data_cache() -> None:
    with _CANDLE_CACHE_LOCK:
        _CANDLE_CACHE.clear()


def _read_json(url: str, headers: dict[str, str] | None = None) -> dict:
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def _stooq_daily(symbol: str, days: int) -> pd.DataFrame:
    stooq_symbol = symbol.lower().replace(".", "-") + ".us"
    start = (date.today() - timedelta(days=days + 90)).strftime("%Y%m%d")
    end = date.today().strftime("%Y%m%d")
    url = (
        "https://stooq.com/q/d/l/?"
        + urllib.parse.urlencode({"s": stooq_symbol, "d1": start, "d2": end, "i": "d"})
    )
    with urllib.request.urlopen(url, timeout=15) as response:
        raw = response.read().decode("utf-8")
    if "No data" in raw or len(raw.strip().splitlines()) < 30:
        raise ValueError("Stooq returned no usable history.")
    df = pd.read_csv(StringIO(raw))
    df["Date"] = pd.to_datetime(df["Date"])
    return df.dropna().tail(days).reset_index(drop=True)


def _polygon_aggregates(symbol: str, days: int, interval: str) -> pd.DataFrame:
    api_key = env("POLYGON_API_KEY")
    if not api_key:
        raise RuntimeError("POLYGON_API_KEY is not configured.")
    if interval == "minute":
        multiplier, timespan = 1, "minute"
    elif interval == "daily":
        multiplier, timespan = 1, "day"
    else:
        multiplier, timespan = 1, "hour"
    start = (date.today() - timedelta(days=min(days, 720))).isoformat()
    end = date.today().isoformat()
    url = (
        f"https://api.polygon.io/v2/aggs/ticker/{symbol}/range/"
        f"{multiplier}/{timespan}/{start}/{end}?"
        + urllib.parse.urlencode({"adjusted": "true", "sort": "asc", "limit": 50000, "apiKey": api_key})
    )
    payload = _read_json(url)
    rows = payload.get("results", [])
    if not rows:
        raise ValueError(payload.get("error") or "Polygon returned no candles.")
    df = pd.DataFrame(rows).rename(
        columns={"t": "Date", "o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"}
    )
    df["Date"] = pd.to_datetime(df["Date"], unit="ms")
    return df[["Date", "Open", "High", "Low", "Close", "Volume"]].dropna().reset_index(drop=True)


def _yahoo_chart(symbol: str, days: int, interval: str) -> pd.DataFrame:
    yahoo_interval = {"minute": "1m", "hour": "1h", "daily": "1d"}.get(interval, "1h")
    if yahoo_interval == "1m":
        yahoo_range = f"{min(days, 7)}d"
    elif yahoo_interval == "1h":
        yahoo_range = f"{min(days, 730)}d"
    else:
        yahoo_range = f"{min(days, 1825)}d"
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?"
        + urllib.parse.urlencode({"range": yahoo_range, "interval": yahoo_interval, "includePrePost": "true"})
    )
    payload = _read_json(url, {"User-Agent": "Mozilla/5.0"})
    result = payload.get("chart", {}).get("result", [])
    if not result:
        error = payload.get("chart", {}).get("error")
        raise ValueError(error or "Yahoo returned no chart result.")
    block = result[0]
    quote = block.get("indicators", {}).get("quote", [{}])[0]
    timestamps = block.get("timestamp", [])
    if not timestamps:
        raise ValueError("Yahoo returned no timestamps.")
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(timestamps, unit="s"),
            "Open": quote.get("open", []),
            "High": quote.get("high", []),
            "Low": quote.get("low", []),
            "Close": quote.get("close", []),
            "Volume": quote.get("volume", []),
        }
    )
    return df.dropna().reset_index(drop=True)


def _schwab_price_history(symbol: str, days: int, interval: str) -> pd.DataFrame:
    token = env("SCHWAB_MARKET_DATA_ACCESS_TOKEN") or env("SCHWAB_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("Schwab market data access token is not configured yet.")
    base = "https://api.schwabapi.com/marketdata/v1/pricehistory"
    frequency_type = "minute" if interval == "minute" else "daily"
    frequency = 1 if interval == "minute" else 1
    period_type = "day" if interval == "minute" else "year"
    period = min(days, 10) if interval == "minute" else max(1, round(days / 365))
    params = {
        "symbol": symbol,
        "periodType": period_type,
        "period": period,
        "frequencyType": frequency_type,
        "frequency": frequency,
        "needExtendedHoursData": "true",
    }
    payload = schwab_read_json(base + "?" + urllib.parse.urlencode(params), "market")
    candles = payload.get("candles", [])
    if not candles:
        raise ValueError(payload.get("message") or "Schwab returned no candles.")
    df = pd.DataFrame(candles).rename(
        columns={"datetime": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    )
    df["Date"] = pd.to_datetime(df["Date"], unit="ms")
    return df[["Date", "Open", "High", "Low", "Close", "Volume"]].dropna().reset_index(drop=True)


def load_schwab_market_data(symbol: str, days: int = 240, interval: str = "daily") -> MarketResult:
    data = _schwab_price_history(symbol, days, interval)
    return MarketResult(
        data=data,
        source="Schwab Trader API",
        interval=interval,
        status=[{"provider": "Schwab Trader API", "status": "active"}],
    )


def _load_market_data_uncached(symbol: str, days: int, interval: str = "hour") -> MarketResult:
    status: list[dict[str, str]] = []
    fmp_enabled = env("ENABLE_FMP", "false").lower() == "true"
    providers = [
        ("Schwab Trader API", lambda: _schwab_price_history(symbol, days, interval), configured("SCHWAB_MARKET_DATA_ACCESS_TOKEN") or configured("SCHWAB_ACCESS_TOKEN")),
        ("FMP historical chart", lambda: fetch_intraday_chart(symbol, days, interval), configured("FMP_API_KEY") and fmp_enabled),
        ("Polygon aggregates", lambda: _polygon_aggregates(symbol, days, interval), configured("POLYGON_API_KEY")),
        ("Yahoo Finance chart fallback", lambda: _yahoo_chart(symbol, days, interval), True),
        ("Stooq daily fallback", lambda: _stooq_daily(symbol, days), True),
    ]
    for name, loader, is_configured in providers:
        if not is_configured:
            status.append({"provider": name, "status": "not configured"})
            continue
        try:
            df = loader()
            used_interval = interval if name != "Stooq daily fallback" else "daily"
            status.append({"provider": name, "status": "active"})
            return MarketResult(df, name, used_interval, status)
        except Exception as exc:
            status.append({"provider": name, "status": f"failed: {exc}"})
    raise RuntimeError("No market data provider returned usable candles.")


def load_market_data(symbol: str, days: int, interval: str = "hour") -> MarketResult:
    """Load candles with stable-history reuse and incremental current-bar merging.

    Completed bars are retained in the process cache. At the interval-specific
    refresh boundary, only the returned timestamps are replaced, so a forming
    bar can change without reprocessing or discarding older history.
    """

    clean_symbol = str(symbol or "").strip().upper()
    clean_days = max(1, int(days))
    clean_interval = str(interval or "hour").lower()
    key = (clean_symbol, clean_days, clean_interval)
    now = time.time()
    with _CANDLE_CACHE_LOCK:
        cached = _CANDLE_CACHE.get(key)
        if cached and now - cached.fetched_at < _candle_refresh_seconds(clean_interval):
            result = _copy_result(cached.result)
            result.status.append({"provider": "Historical candle cache", "status": "fresh"})
            return _overlay_forming_candle(result, clean_symbol, clean_interval)

    try:
        fresh = _load_market_data_uncached(clean_symbol, clean_days, clean_interval)
    except Exception:
        with _CANDLE_CACHE_LOCK:
            stale = _CANDLE_CACHE.get(key)
            if stale:
                result = _copy_result(stale.result)
                age = max(0.0, now - stale.fetched_at)
                result.status.append({"provider": "Historical candle cache", "status": f"stale fallback ({age:.0f}s old)"})
                return _overlay_forming_candle(result, clean_symbol, clean_interval)
        raise

    with _CANDLE_CACHE_LOCK:
        previous = _CANDLE_CACHE.get(key)
        if previous and not previous.result.data.empty and not fresh.data.empty:
            old_frame = previous.result.data.copy()
            new_frame = fresh.data.copy()
            old_frame["Date"] = pd.to_datetime(old_frame["Date"], errors="coerce")
            new_frame["Date"] = pd.to_datetime(new_frame["Date"], errors="coerce")
            frequency = {"minute": "min", "hour": "h", "daily": "D"}.get(clean_interval, "h")
            current_bucket = pd.Timestamp.now(tz="UTC").tz_localize(None).floor(frequency)
            immutable = old_frame[old_frame["Date"] < current_bucket]
            forming = new_frame[new_frame["Date"] >= current_bucket]
            unseen_history = new_frame[~new_frame["Date"].isin(immutable["Date"]) & (new_frame["Date"] < current_bucket)]
            merged = pd.concat([immutable, unseen_history, forming], ignore_index=True)
            merged = merged.dropna(subset=["Date"]).drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
            fresh = MarketResult(merged.tail(max(clean_days, len(fresh.data))).reset_index(drop=True), fresh.source, fresh.interval, fresh.status)
        _CANDLE_CACHE[key] = _CandleCacheEntry(_copy_result(fresh), now)
    return _overlay_forming_candle(_copy_result(fresh), clean_symbol, clean_interval)
