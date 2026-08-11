from __future__ import annotations

import json
import urllib.parse
import urllib.request
import urllib.error
from datetime import date, timedelta

from .config import env


def _json_get(url: str, headers: dict[str, str] | None = None) -> object:
    request = urllib.request.Request(url, headers=headers or {"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"HTTP {exc.code}: {body[:300]}") from exc


def fetch_finnhub_company_news(symbol: str, limit: int) -> list[dict[str, str]]:
    token = env("FINNHUB_API_KEY")
    if not token:
        raise RuntimeError("FINNHUB_API_KEY is not configured.")
    end = date.today()
    start = end - timedelta(days=21)
    url = "https://finnhub.io/api/v1/company-news?" + urllib.parse.urlencode(
        {"symbol": symbol, "from": start.isoformat(), "to": end.isoformat(), "token": token}
    )
    payload = _json_get(url)
    if not isinstance(payload, list):
        raise ValueError("Finnhub returned unexpected payload.")
    rows = []
    for item in payload[:limit]:
        rows.append(
            {
                "title": str(item.get("headline") or "").strip(),
                "published": str(item.get("datetime") or ""),
                "source": str(item.get("source") or "Finnhub"),
                "link": str(item.get("url") or ""),
                "provider": "Finnhub Company News",
                "latency": "provider API",
            }
        )
    return [row for row in rows if row["title"]]


def fetch_alpha_vantage_news(symbol: str, limit: int) -> list[dict[str, str]]:
    key = env("ALPHA_VANTAGE_API_KEY")
    if not key:
        raise RuntimeError("ALPHA_VANTAGE_API_KEY is not configured.")
    url = "https://www.alphavantage.co/query?" + urllib.parse.urlencode(
        {
            "function": "NEWS_SENTIMENT",
            "tickers": symbol,
            "sort": "LATEST",
            "limit": limit,
            "apikey": key,
        }
    )
    payload = _json_get(url)
    if isinstance(payload, dict) and ("Note" in payload or "Information" in payload):
        raise RuntimeError(str(payload.get("Note") or payload.get("Information")))
    feed = payload.get("feed", []) if isinstance(payload, dict) else []
    rows = []
    for item in feed[:limit]:
        rows.append(
            {
                "title": str(item.get("title") or "").strip(),
                "published": str(item.get("time_published") or ""),
                "source": str(item.get("source") or "Alpha Vantage"),
                "link": str(item.get("url") or ""),
                "provider": "Alpha Vantage News Sentiment",
                "latency": "provider API",
                "provider_sentiment": str(item.get("overall_sentiment_label") or ""),
                "provider_sentiment_score": str(item.get("overall_sentiment_score") or ""),
            }
        )
    return [row for row in rows if row["title"]]


def fetch_benzinga_news(symbol: str, limit: int) -> list[dict[str, str]]:
    token = env("BENZINGA_API_KEY")
    if not token:
        raise RuntimeError("BENZINGA_API_KEY is not configured.")
    url = "https://api.benzinga.com/api/v2/news?" + urllib.parse.urlencode(
        {
            "token": token,
            "tickers": symbol,
            "pagesize": limit,
            "displayOutput": "full",
            "sort": "created:desc",
        }
    )
    payload = _json_get(url, {"User-Agent": "Mozilla/5.0", "accept": "application/json"})
    rows_payload = payload if isinstance(payload, list) else payload.get("data", []) if isinstance(payload, dict) else []
    rows = []
    for item in rows_payload[:limit]:
        created = item.get("created") or item.get("updated") or item.get("published") or ""
        raw_channels = item.get("channels", [])
        if isinstance(raw_channels, list):
            channel_names = [
                str(channel.get("name") if isinstance(channel, dict) else channel)
                for channel in raw_channels
            ]
        else:
            channel_names = []
        rows.append(
            {
                "title": str(item.get("title") or "").strip(),
                "published": str(created),
                "source": "Benzinga",
                "link": str(item.get("url") or ""),
                "provider": "Benzinga News",
                "latency": "provider API",
                "channels": ",".join(name for name in channel_names if name),
            }
        )
    return [row for row in rows if row["title"]]
