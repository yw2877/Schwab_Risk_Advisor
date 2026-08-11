from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
import threading
import time

import pandas as pd

from .config import configured, env
from .fmp import fetch_stock_news
from .news_providers import (
    fetch_alpha_vantage_news,
    fetch_benzinga_news,
    fetch_finnhub_company_news,
)


@dataclass
class NewsResult:
    items: list[dict[str, str]]
    status: list[dict[str, str]]
    fetched_at: float = 0.0
    cache_state: str = "fresh"


_NEWS_CACHE: dict[tuple[str, int], NewsResult] = {}
_NEWS_CACHE_LOCK = threading.RLock()


def _copy_news_result(result: NewsResult, cache_state: str | None = None) -> NewsResult:
    return NewsResult(
        items=[dict(item) for item in result.items],
        status=[dict(item) for item in result.status],
        fetched_at=result.fetched_at,
        cache_state=cache_state or result.cache_state,
    )


def clear_news_cache() -> None:
    with _NEWS_CACHE_LOCK:
        _NEWS_CACHE.clear()


LOW_COST_SOURCES = [
    "Bloomberg",
    "TradingView",
    "CoinDesk",
    "Reuters",
    "CNBC",
    "MarketWatch",
    "Yahoo Finance",
    "Benzinga",
    "Seeking Alpha",
    "Investing.com",
]


def _google_news_source(symbol: str, source: str, limit: int) -> list[dict[str, str]]:
    query = f'{symbol} stock source:"{source}"'
    url = (
        "https://news.google.com/rss/search?"
        + urllib.parse.urlencode({"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    )
    with urllib.request.urlopen(url, timeout=12) as response:
        xml = response.read()
    root = ET.fromstring(xml)
    rows = []
    for item in root.findall(".//item")[:limit]:
        rows.append(
            {
                "title": re.sub(r"\s+", " ", item.findtext("title", default="")).strip(),
                "published": item.findtext("pubDate", default=""),
                "source": source,
                "link": item.findtext("link", default=""),
                "provider": "Google News RSS",
                "latency": "near-real-time RSS/search, not exchange-grade",
            }
        )
    return rows


def _bloomberg_realtime(symbol: str, limit: int) -> list[dict[str, str]]:
    if not configured("BLOOMBERG_API_MODE"):
        raise RuntimeError("BLOOMBERG_API_MODE is not configured. Real-time Bloomberg requires Bloomberg entitlement.")
    raise NotImplementedError("Bloomberg connector placeholder: add BLPAPI/B-PIPE/SAPI client once credentials are available.")


def _fetch_multi_source_news_uncached(symbol: str, per_source_limit: int = 3) -> NewsResult:
    status: list[dict[str, str]] = []
    items: list[dict[str, str]] = []
    tasks: list[tuple[str, str, object]] = [
        ("Bloomberg real-time", "bloomberg", lambda: _bloomberg_realtime(symbol, per_source_limit)),
    ]

    if configured("FMP_API_KEY") and env("ENABLE_FMP", "false").lower() == "true":
        tasks.append(("FMP Stock News", "api", lambda: fetch_stock_news(symbol, per_source_limit * 5)))
    else:
        status.append({"provider": "FMP Stock News", "status": "disabled"})

    provider_calls = [
        ("Finnhub Company News", fetch_finnhub_company_news, configured("FINNHUB_API_KEY")),
        ("Benzinga News", fetch_benzinga_news, configured("BENZINGA_API_KEY")),
        ("Alpha Vantage News Sentiment", fetch_alpha_vantage_news, configured("ALPHA_VANTAGE_API_KEY")),
    ]
    for name, fetcher, is_configured in provider_calls:
        if not is_configured:
            status.append({"provider": name, "status": "not configured"})
            continue
        tasks.append((name, "api", lambda fetcher=fetcher: fetcher(symbol, per_source_limit * 5)))

    for source in LOW_COST_SOURCES:
        tasks.append((source, "rss", lambda source=source: _google_news_source(symbol, source, per_source_limit)))

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(tasks)))) as executor:
        futures = {executor.submit(fetcher): (name, kind) for name, kind, fetcher in tasks}
        for future in as_completed(futures):
            name, kind = futures[future]
            try:
                provider_items = future.result()
                items.extend(provider_items)
                if kind == "rss":
                    detail = f"active via Google News RSS ({len(provider_items)} items)"
                else:
                    detail = f"active ({len(provider_items)} items)"
                status.append({"provider": name, "status": detail})
            except Exception as exc:
                prefix = "not active" if kind == "bloomberg" else "failed"
                status.append({"provider": name, "status": f"{prefix}: {exc}"})

    seen = set()
    unique_items = []
    for item in items:
        key = item.get("title", "").lower()
        if key and key not in seen:
            unique_items.append(item)
            seen.add(key)

    if not unique_items:
        raise RuntimeError("No configured news provider returned headlines.")
    return NewsResult(unique_items, status, fetched_at=time.time(), cache_state="fresh")


def fetch_multi_source_news(symbol: str, per_source_limit: int = 3) -> NewsResult:
    """Fetch news independently from quotes with a short stale-if-error cache."""

    clean_symbol = str(symbol or "").strip().upper()
    clean_limit = max(1, int(per_source_limit))
    key = (clean_symbol, clean_limit)
    ttl = max(10.0, float(env("NEWS_CACHE_SECONDS", "30") or 30))
    now = time.time()
    with _NEWS_CACHE_LOCK:
        cached = _NEWS_CACHE.get(key)
        if cached and now - cached.fetched_at < ttl:
            return _copy_news_result(cached, "fresh-cache")
    try:
        result = _fetch_multi_source_news_uncached(clean_symbol, clean_limit)
    except Exception:
        with _NEWS_CACHE_LOCK:
            cached = _NEWS_CACHE.get(key)
            if cached:
                fallback = _copy_news_result(cached, "stale-fallback")
                fallback.status.append(
                    {"provider": "News cache", "status": f"serving last successful result ({now - cached.fetched_at:.0f}s old)"}
                )
                return fallback
        raise
    with _NEWS_CACHE_LOCK:
        _NEWS_CACHE[key] = _copy_news_result(result)
    return result


def status_frame(status: list[dict[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(status)
