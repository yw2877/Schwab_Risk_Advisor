from __future__ import annotations

import json
import urllib.parse
import urllib.request
import urllib.error
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from .config import env


FMP_BASE_URL = "https://financialmodelingprep.com/stable"


@dataclass
class FmpBundle:
    quote: dict
    candles: pd.DataFrame
    news: list[dict[str, str]]
    earnings: pd.DataFrame


def _api_key() -> str:
    key = env("FMP_API_KEY")
    if not key:
        raise RuntimeError("FMP_API_KEY is not configured.")
    return key


def _read_json_base(base_url: str, path: str, params: dict[str, object]) -> object:
    query = dict(params)
    query["apikey"] = _api_key()
    url = f"{base_url}/{path}?" + urllib.parse.urlencode(query)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FMP HTTP {exc.code}: {body[:400]}") from exc


def _read_json(path: str, params: dict[str, object]) -> object:
    return _read_json_base(FMP_BASE_URL, path, params)


def fetch_quote(symbol: str) -> dict:
    payload = _read_json("quote", {"symbol": symbol})
    if not isinstance(payload, list) or not payload:
        raise ValueError("FMP quote returned no rows.")
    return payload[0]


def fetch_intraday_chart(symbol: str, days: int, interval: str) -> pd.DataFrame:
    endpoint_interval = {"minute": "1min", "hour": "1hour", "daily": "1day"}.get(interval, "1hour")
    if endpoint_interval == "1day":
        payload = _read_json("historical-price-eod/full", {"symbol": symbol})
        rows = payload if isinstance(payload, list) else payload.get("historical", [])
    else:
        payload = _read_json(f"historical-chart/{endpoint_interval}", {"symbol": symbol})
        rows = payload if isinstance(payload, list) else []
    if not rows:
        raise ValueError(f"FMP {endpoint_interval} chart returned no candles.")

    df = pd.DataFrame(rows)
    rename_map = {
        "date": "Date",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
    }
    df = df.rename(columns=rename_map)
    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"FMP chart missing columns: {', '.join(missing)}")
    df["Date"] = pd.to_datetime(df["Date"])
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    cutoff = pd.Timestamp(date.today() - timedelta(days=days + 5))
    return df[required].dropna().sort_values("Date").loc[lambda x: x["Date"] >= cutoff].reset_index(drop=True)


def fetch_stock_news(symbol: str, limit: int = 20) -> list[dict[str, str]]:
    payload = _read_json("news/stock", {"symbols": symbol, "limit": limit})
    if not isinstance(payload, list):
        raise ValueError("FMP stock news returned unexpected payload.")
    rows = []
    for item in payload[:limit]:
        rows.append(
            {
                "title": str(item.get("title") or item.get("headline") or "").strip(),
                "published": str(item.get("publishedDate") or item.get("date") or ""),
                "source": str(item.get("site") or item.get("publisher") or "FMP"),
                "link": str(item.get("url") or ""),
                "provider": "FMP Stock News",
                "latency": "provider API",
            }
        )
    return [row for row in rows if row["title"]]


def fetch_earnings(symbol: str, limit: int = 8) -> pd.DataFrame:
    payload = _read_json("earnings", {"symbol": symbol})
    rows = payload if isinstance(payload, list) else []
    if not rows:
        return pd.DataFrame(columns=["date", "eps", "epsEstimated", "revenue", "revenueEstimated"])
    df = pd.DataFrame(rows).head(limit)
    return df


def fetch_bundle(symbol: str, days: int, interval: str, news_limit: int = 20) -> FmpBundle:
    return FmpBundle(
        quote=fetch_quote(symbol),
        candles=fetch_intraday_chart(symbol, days, interval),
        news=fetch_stock_news(symbol, news_limit),
        earnings=fetch_earnings(symbol),
    )
