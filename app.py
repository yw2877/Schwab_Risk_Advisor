from __future__ import annotations

import asyncio
import math
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo
from uuid import uuid4

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from shiny import App, Inputs, Outputs, Session, reactive, render, req, ui
from shiny.types import SilentException
from shinywidgets import output_widget, render_plotly
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from connectors.config import env, load_dotenv
from connectors.market_data import MarketResult, clear_market_data_cache, load_market_data
from connectors.news import clear_news_cache, fetch_multi_source_news, status_frame
from connectors.openai_analysis import (
    analyze_market_with_gpt,
    analyze_news_features_with_gpt,
    clear_ai_result_cache,
)
from connectors.realtime_market import get_market_data_hub
from connectors.site_account_web import attach_account_routes, session_token
from connectors.schwab_account import account_summary_frame, fetch_account_numbers, orders_frame, positions_frame
from connectors.schwab_trading import place_equity_order, schwab_link_readiness, schwab_trading_status
from engine.alerts import AlertRuleConfig, evaluate_alerts
from engine.ai_paper_trading import (
    generate_strategy_signals,
    mark_to_market,
    mark_symbol_to_market,
    read_trades,
    replay_strategies,
    run_ai_paper_cycle,
    summarize_performance,
    trust_score_table,
)
from engine.ai_portfolio_manager import (
    PortfolioConfig,
    apply_portfolio_plan,
    build_profile_portfolio_plans,
    build_portfolio_plan,
    mark_portfolio_to_market,
    read_portfolio_trades,
    save_portfolio_trades,
    score_watchlist_opportunities,
    start_new_portfolio_run,
    summarize_portfolio,
)
from engine.adaptive_recommendation import (
    build_client_trade_recommendations,
    merge_llm_news_signals,
    parse_holdings,
)
from engine.customer_experience import (
    build_named_portfolio_summaries,
    build_near_term_order_ideas,
    build_notable_data_rows,
)
from engine.manual_paper_trading import (
    apply_manual_paper_order,
    apply_recommended_paper_plan,
    empty_manual_trades,
    manual_paper_holdings,
    mark_manual_to_market,
    read_manual_trades,
    save_manual_trades,
    summarize_manual_trades,
)
from engine.margin_simulator import (
    MarginConfig,
    accrue_margin_costs,
    enforce_margin_calls,
    ensure_margin_account,
    margin_snapshot,
    read_margin_accounts,
    reset_margin_accounts,
)
from engine.market_scanner import (
    fresh_scan_cache,
    full_market_screen_status,
    read_full_market_screen,
    read_scan_state,
    scan_cache_status,
)
from engine.technical_indicators import (
    add_technical_indicators,
    latest_indicator_snapshot,
    technical_score_snapshot,
)
from engine.evolution import (
    EvolutionConfig,
    evolved_ensemble_decision,
    read_predictions,
    read_registry,
    run_evolution_cycle,
)
from engine.performance_validation import (
    evolution_validation,
    paper_agent_validation,
    portfolio_validation,
    validation_events,
    validation_kpis,
)
from engine.realtime_pnl import get_realtime_pnl_tracker
from engine.paper_storage import paper_storage
from engine.site_accounts import SITE_ACCOUNTS
from engine.trading import (
    RiskLimits,
    append_order_log,
    draft_to_schwab_payload,
    make_order_draft,
    read_order_log,
)


load_dotenv()

MARKET_DATA_HUB = get_market_data_hub()
REALTIME_PNL_TRACKER = get_realtime_pnl_tracker(MARKET_DATA_HUB)


POPULAR_SYMBOLS = {
    "Mega-cap Tech": {
        "TSLA - Tesla": "TSLA",
        "AAPL - Apple": "AAPL",
        "MSFT - Microsoft": "MSFT",
        "NVDA - Nvidia": "NVDA",
        "AMZN - Amazon": "AMZN",
        "META - Meta Platforms": "META",
        "GOOGL - Alphabet Class A": "GOOGL",
        "NFLX - Netflix": "NFLX",
        "AMD - Advanced Micro Devices": "AMD",
        "AVGO - Broadcom": "AVGO",
        "CRM - Salesforce": "CRM",
        "ORCL - Oracle": "ORCL",
        "ADBE - Adobe": "ADBE",
        "INTC - Intel": "INTC",
        "MU - Micron": "MU",
    },
    "Indexes / ETFs": {
        "SPY - S&P 500 ETF": "SPY",
        "QQQ - Nasdaq 100 ETF": "QQQ",
        "DIA - Dow ETF": "DIA",
        "IWM - Russell 2000 ETF": "IWM",
        "VTI - Total US Market ETF": "VTI",
        "VOO - Vanguard S&P 500 ETF": "VOO",
        "XLK - Technology ETF": "XLK",
        "XLF - Financials ETF": "XLF",
        "XLE - Energy ETF": "XLE",
        "XLV - Healthcare ETF": "XLV",
        "XLY - Consumer Discretionary ETF": "XLY",
        "XLP - Consumer Staples ETF": "XLP",
        "TLT - 20+ Year Treasury ETF": "TLT",
        "GLD - Gold ETF": "GLD",
        "USO - Oil ETF": "USO",
    },
    "Financials": {
        "JPM - JPMorgan Chase": "JPM",
        "BAC - Bank of America": "BAC",
        "GS - Goldman Sachs": "GS",
        "MS - Morgan Stanley": "MS",
        "SCHW - Charles Schwab": "SCHW",
        "C - Citigroup": "C",
        "WFC - Wells Fargo": "WFC",
        "V - Visa": "V",
        "MA - Mastercard": "MA",
        "COIN - Coinbase": "COIN",
        "HOOD - Robinhood": "HOOD",
    },
    "Industrials / Consumer": {
        "BA - Boeing": "BA",
        "CAT - Caterpillar": "CAT",
        "GE - GE Aerospace": "GE",
        "DIS - Disney": "DIS",
        "NKE - Nike": "NKE",
        "SBUX - Starbucks": "SBUX",
        "MCD - McDonald's": "MCD",
        "COST - Costco": "COST",
        "WMT - Walmart": "WMT",
        "HD - Home Depot": "HD",
        "TGT - Target": "TGT",
    },
    "Healthcare / Energy": {
        "LLY - Eli Lilly": "LLY",
        "UNH - UnitedHealth": "UNH",
        "JNJ - Johnson & Johnson": "JNJ",
        "PFE - Pfizer": "PFE",
        "MRNA - Moderna": "MRNA",
        "XOM - Exxon Mobil": "XOM",
        "CVX - Chevron": "CVX",
        "OXY - Occidental": "OXY",
        "SLB - Schlumberger": "SLB",
    },
}

BROAD_US_TRADABLE_SYMBOLS = [
    "A", "AA", "AAL", "AAPL", "ABBV", "ABNB", "ABT", "ACN", "ADBE", "ADI", "ADM", "ADP", "ADSK", "AEP", "AFL", "AFRM",
    "AGG", "AI", "AIG", "ALB", "AMAT", "AMD", "AMGN", "AMT", "AMZN", "ANET", "APA", "APP", "ARKK", "ARM", "ASML",
    "AVGO", "AXP", "AZN", "BA", "BABA", "BAC", "BAX", "BBY", "BIDU", "BIIB", "BITO", "BK", "BKNG", "BKR", "BLK",
    "BMY", "BP", "BRK.B", "BSX", "BX", "C", "CAT", "CCL", "CELH", "CFG", "CHWY", "CL", "CMCSA", "CME", "CMG",
    "CNC", "COF", "COIN", "COP", "COST", "CPB", "CPNG", "CRM", "CRWD", "CSCO", "CVS", "CVX", "DASH", "DDOG",
    "DE", "DIA", "DIS", "DKNG", "DOCU", "DOW", "DXY", "EA", "EBAY", "EEM", "EFA", "EL", "ELV", "EMR", "ENPH",
    "EOG", "EPD", "ET", "ETN", "EWZ", "EXC", "F", "FCX", "FDX", "FSLR", "FTNT", "FXI", "GDX", "GE", "GILD",
    "GLD", "GM", "GOOG", "GOOGL", "GS", "HAL", "HD", "HIMS", "HLT", "HOOD", "HPE", "HYG", "IBM", "IBIT", "INTC",
    "INTU", "IONQ", "IWM", "JCI", "JD", "JNJ", "JPM", "KHC", "KO", "KR", "LAC", "LCID", "LI", "LLY", "LMT",
    "LOW", "LULU", "LUV", "LYFT", "MA", "MARA", "MCD", "MCHP", "MDB", "MDT", "MELI", "META", "MMM", "MO", "MRK",
    "MRNA", "MRVL", "MS", "MSFT", "MSTR", "MU", "NCLH", "NEE", "NET", "NFLX", "NIO", "NKE", "NOC", "NOW", "NVDA",
    "O", "OKTA", "ON", "ORCL", "OXY", "PANW", "PARA", "PATH", "PBR", "PEP", "PFE", "PG", "PLTR", "PYPL", "QCOM",
    "QQQ", "QS", "RBLX", "RDDT", "REGN", "RIOT", "RIVN", "ROKU", "RTX", "SBUX", "SCHW", "SHOP", "SLB", "SLV",
    "SMCI", "SNAP", "SNOW", "SO", "SOFI", "SPOT", "SPY", "SQ", "STLA", "T", "TGT", "TLT", "TMO", "TMUS", "TOST",
    "TSLA", "TSM", "TXN", "U", "UAL", "UBER", "UNH", "UPS", "USB", "USO", "V", "VALE", "VIXY", "VLO", "VOO",
    "VTI", "VZ", "WBD", "WFC", "WMT", "XBI", "XHB", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU",
    "XLV", "XLY", "XOM", "XPEV", "XYZ", "YINN", "ZM", "ZS",
]

POPULAR_SYMBOLS["Broad US Tradable Sample"] = {symbol: symbol for symbol in BROAD_US_TRADABLE_SYMBOLS}

SYMBOL_SEARCH_CHOICES = {
    group: {symbol: label for label, symbol in symbols.items()}
    for group, symbols in POPULAR_SYMBOLS.items()
}
KNOWN_SYMBOL_LABELS = {
    symbol: label
    for symbols in POPULAR_SYMBOLS.values()
    for label, symbol in symbols.items()
}
KNOWN_LABEL_TO_SYMBOL = {label.upper(): symbol for symbol, label in KNOWN_SYMBOL_LABELS.items()}
SYMBOL_PATTERN = re.compile(r"^[A-Z][A-Z0-9]{0,7}([.-][A-Z])?$")

DEFAULT_UNIVERSE = ["TSLA", "SPY", "QQQ", "AAPL", "MSFT", "NVDA"]
MARKET_UNIVERSE_CHOICES = {
    "all_us": "All US listed symbols (live directory)",
    "broad": "Broad US equities + ETFs",
    "liquid": "US liquid universe",
    "tech": "Mega-cap technology",
    "etf": "Indexes and ETFs",
    "financials": "Financials",
    "consumer_industrials": "Consumer and industrials",
    "healthcare_energy": "Healthcare and energy",
    "custom": "Custom only",
}
MARKET_UNIVERSE_CHOICES_ZH = {
    "all_us": "全部美股上市标的（实时目录）",
    "broad": "广泛美股与 ETF",
    "liquid": "高流动性美股范围",
    "tech": "大型科技股",
    "etf": "指数与 ETF",
    "financials": "金融股",
    "consumer_industrials": "消费与工业股",
    "healthcare_energy": "医疗与能源股",
    "custom": "仅自定义股票",
}
MARGIN_PROFILE_CHOICES = {
    "CASH": "Cash account (1x)",
    "REG_T": "Reg T margin (up to 2x)",
    "PORTFOLIO_MARGIN": "Portfolio margin research (up to 4x)",
}
MARGIN_PROFILE_CHOICES_ZH = {
    "CASH": "现金账户（1 倍）",
    "REG_T": "Reg T 保证金（最高 2 倍）",
    "PORTFOLIO_MARGIN": "投资组合保证金研究（最高 4 倍）",
}
MARKET_UNIVERSE_SYMBOLS = {
    "all_us": [],
    "broad": BROAD_US_TRADABLE_SYMBOLS,
    "liquid": [
        "TSLA", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "NFLX", "AMD", "AVGO",
        "SPY", "QQQ", "DIA", "IWM", "VTI", "VOO", "XLK", "XLF", "XLE", "XLV",
        "JPM", "BAC", "GS", "MS", "SCHW", "C", "WFC", "V", "MA", "COIN",
    ],
    "tech": ["TSLA", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "NFLX", "AMD", "AVGO", "CRM", "ORCL", "ADBE", "INTC", "MU"],
    "etf": ["SPY", "QQQ", "DIA", "IWM", "VTI", "VOO", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "TLT", "GLD", "USO"],
    "financials": ["JPM", "BAC", "GS", "MS", "SCHW", "C", "WFC", "V", "MA", "COIN", "HOOD"],
    "consumer_industrials": ["BA", "CAT", "GE", "DIS", "NKE", "SBUX", "MCD", "COST", "WMT", "HD", "TGT"],
    "healthcare_energy": ["LLY", "UNH", "JNJ", "PFE", "MRNA", "XOM", "CVX", "OXY", "SLB"],
    "custom": [],
}


POSITIVE_WORDS = {
    "beat",
    "beats",
    "upgrade",
    "upgraded",
    "growth",
    "profit",
    "profits",
    "strong",
    "surge",
    "surges",
    "bullish",
    "record",
    "outperform",
    "raises",
    "raised",
    "buy",
    "optimistic",
    "expansion",
    "inflows",
    "higher",
}

NEGATIVE_WORDS = {
    "miss",
    "misses",
    "downgrade",
    "downgraded",
    "loss",
    "losses",
    "weak",
    "plunge",
    "plunges",
    "bearish",
    "lawsuit",
    "probe",
    "investigation",
    "cuts",
    "cut",
    "sell",
    "risk",
    "risks",
    "outflows",
    "lower",
}

EVENT_WORDS = {
    "earnings": "earnings",
    "revenue": "earnings",
    "profit": "earnings",
    "fed": "macro",
    "rates": "macro",
    "inflation": "macro",
    "regulator": "regulatory",
    "sec": "regulatory",
    "finra": "regulatory",
    "lawsuit": "legal",
    "acquisition": "m&a",
    "merger": "m&a",
    "analyst": "rating",
    "upgrade": "rating",
    "downgrade": "rating",
}


def resolve_symbol(symbol, default: str | None = None) -> tuple[str, str | None]:
    raw = str(symbol or "").strip()
    if not raw:
        return (default or ""), "empty"
    if raw.upper() in KNOWN_LABEL_TO_SYMBOL:
        return KNOWN_LABEL_TO_SYMBOL[raw.upper()], None
    if ":" in raw:
        raw = raw.rsplit(":", 1)[-1]
    raw = raw.lstrip("$").strip()
    if " - " in raw:
        raw = raw.split(" - ", 1)[0]
    elif re.search(r"\s", raw):
        return (default or ""), f"free-text company names are not accepted as tickers: {symbol}"
    normalized = re.sub(r"[^A-Za-z0-9.-]", "", raw).upper().replace("-", ".")
    if not normalized:
        return (default or ""), f"invalid symbol input: {symbol}"
    if not SYMBOL_PATTERN.match(normalized):
        return (default or ""), f"rejected invalid symbol: {symbol}"
    return normalized, None


def normalize_symbol(symbol, default: str = "TSLA") -> str:
    normalized, _ = resolve_symbol(symbol, default=default)
    return normalized or default


def empty_price_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])


def parse_symbol_list(raw, max_symbols: int = 8, fallback: list[str] | None = None) -> tuple[list[str], list[str]]:
    symbols = []
    rejected = []
    if isinstance(raw, (list, tuple, set)):
        tokens = list(raw)
    else:
        tokens = re.split(r"[,;\s]+", raw or "")
    for token in tokens:
        symbol, error = resolve_symbol(token)
        if error and str(token or "").strip():
            rejected.append(str(token))
            continue
        if symbol and symbol not in symbols:
            symbols.append(symbol)
    if not symbols and fallback:
        symbols = list(fallback)
    return symbols[:max_symbols], rejected


def parse_watchlist(raw, max_symbols: int = 8) -> list[str]:
    symbols, _ = parse_symbol_list(raw, max_symbols=max_symbols, fallback=DEFAULT_UNIVERSE[:max_symbols])
    return symbols


@lru_cache(maxsize=1)
def load_live_us_symbol_directory() -> list[str]:
    cache_file = Path("data/us_symbol_directory.csv")
    if cache_file.exists() and time.time() - cache_file.stat().st_mtime < 7 * 86_400:
        try:
            cached = pd.read_csv(cache_file)
            symbols = cached["symbol"].dropna().astype(str).str.upper().tolist()
            if symbols:
                return symbols
        except Exception:
            pass
    urls = [
        "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
        "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
    ]
    symbols: list[str] = []
    try:
        for url in urls:
            with urllib.request.urlopen(url, timeout=15) as response:
                raw = response.read().decode("utf-8", errors="ignore")
            lines = [line for line in raw.splitlines() if line and not line.startswith("File Creation Time")]
            if len(lines) < 2:
                continue
            header = lines[0].split("|")
            for line in lines[1:]:
                parts = line.split("|")
                if len(parts) != len(header):
                    continue
                row = dict(zip(header, parts))
                test_issue = row.get("Test Issue", row.get("Test Issue ", "N"))
                if str(test_issue).upper() == "Y":
                    continue
                raw_symbol = row.get("Symbol") or row.get("ACT Symbol") or ""
                symbol = raw_symbol.strip().replace("/", ".").upper()
                if SYMBOL_PATTERN.match(symbol) and symbol not in symbols:
                    symbols.append(symbol)
    except Exception:
        if cache_file.exists():
            try:
                return pd.read_csv(cache_file)["symbol"].dropna().astype(str).str.upper().tolist()
            except Exception:
                pass
        return list(BROAD_US_TRADABLE_SYMBOLS)
    preferred_first = [s for s in BROAD_US_TRADABLE_SYMBOLS if s in symbols]
    rest = [s for s in symbols if s not in preferred_first]
    ordered = preferred_first + rest
    if ordered:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"symbol": ordered}).to_csv(cache_file, index=False)
    return ordered


def market_universe_symbols(universe_key: str) -> list[str]:
    if universe_key == "all_us":
        try:
            symbols = load_live_us_symbol_directory()
            if symbols:
                return symbols
        except Exception:
            return BROAD_US_TRADABLE_SYMBOLS
    return MARKET_UNIVERSE_SYMBOLS.get(universe_key, DEFAULT_UNIVERSE)


@lru_cache(maxsize=32)
def fetch_stooq(symbol: str, days: int) -> pd.DataFrame:
    stooq_symbol = symbol.lower().replace(".", "-") + ".us"
    start = (date.today() - timedelta(days=days + 90)).strftime("%Y%m%d")
    end = date.today().strftime("%Y%m%d")
    url = (
        "https://stooq.com/q/d/l/?"
        + urllib.parse.urlencode({"s": stooq_symbol, "d1": start, "d2": end, "i": "d"})
    )
    with urllib.request.urlopen(url, timeout=12) as response:
        raw = response.read().decode("utf-8")
    if "No data" in raw or len(raw.strip().splitlines()) < 30:
        raise ValueError("Stooq returned no usable price history.")
    rows = [line.split(",") for line in raw.strip().splitlines()]
    header, body = rows[0], rows[1:]
    df = pd.DataFrame(body, columns=header)
    df["Date"] = pd.to_datetime(df["Date"])
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna().tail(days).reset_index(drop=True)


def sample_prices(symbol: str, days: int) -> pd.DataFrame:
    rng = np.random.default_rng(abs(hash(symbol)) % (2**32))
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    drift = 0.00025
    shock = rng.normal(drift, 0.018, len(dates))
    close = 72 * np.exp(np.cumsum(shock))
    open_ = close * (1 + rng.normal(0, 0.006, len(dates)))
    high = np.maximum(open_, close) * (1 + rng.random(len(dates)) * 0.018)
    low = np.minimum(open_, close) * (1 - rng.random(len(dates)) * 0.018)
    volume = rng.integers(4_000_000, 18_000_000, len(dates))
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        }
    )


def load_prices(symbol: str, days: int) -> tuple[pd.DataFrame, str]:
    result = load_market_data(symbol, days, "hour")
    return result.data, result.source


def add_indicators(df: pd.DataFrame, news_score: float) -> pd.DataFrame:
    return add_technical_indicators(df, news_score)


@lru_cache(maxsize=32)
def fetch_news(symbol: str, limit: int) -> list[dict[str, str]]:
    query = f"{symbol} stock market news"
    url = (
        "https://news.google.com/rss/search?"
        + urllib.parse.urlencode({"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    )
    with urllib.request.urlopen(url, timeout=12) as response:
        xml = response.read()
    root = ET.fromstring(xml)
    items = []
    for item in root.findall(".//item")[:limit]:
        title = item.findtext("title", default="")
        published = item.findtext("pubDate", default="")
        link = item.findtext("link", default="")
        source = item.findtext("source", default="News")
        items.append(
            {
                "title": re.sub(r"\s+", " ", title).strip(),
                "published": published,
                "source": source,
                "link": link,
            }
        )
    if not items:
        raise ValueError("No RSS items.")
    return items


def sample_news(symbol: str) -> list[dict[str, str]]:
    today = date.today().strftime("%a, %d %b %Y")
    return [
        {
            "title": f"{symbol} client assets rise as analysts debate rate sensitivity",
            "published": today,
            "source": "Demo News",
            "link": "",
        },
        {
            "title": "Brokerage sector faces margin pressure while trading activity improves",
            "published": today,
            "source": "Demo News",
            "link": "",
        },
        {
            "title": "Financial stocks gain after market expects lower volatility",
            "published": today,
            "source": "Demo News",
            "link": "",
        },
    ]


def score_news(items: list[dict[str, str]]) -> tuple[pd.DataFrame, float, str]:
    rows = []
    keywords: list[str] = []
    for item in items:
        title = item["title"]
        tokens = re.findall(r"[A-Za-z][A-Za-z\-']+", title.lower())
        pos = sum(token in POSITIVE_WORDS for token in tokens)
        neg = sum(token in NEGATIVE_WORDS for token in tokens)
        event_tags = sorted({EVENT_WORDS[token] for token in tokens if token in EVENT_WORDS})
        score = (pos - neg) / max(1, pos + neg)
        direction = "Bullish" if score > 0.15 else "Bearish" if score < -0.15 else "Neutral"
        rows.append(
            {
                "headline": title,
                "source": item["source"],
                "published": item["published"],
                "direction": direction,
                "sentiment_score": round(score, 3),
                "event_tags": ", ".join(event_tags) or "general",
            }
        )
        keywords.extend([t for t in tokens if len(t) > 4 and t not in {"charles", "schwab", "stock"}])
    if not rows:
        return (
            pd.DataFrame(
                columns=[
                    "headline",
                    "source",
                    "published",
                    "direction",
                    "sentiment_score",
                    "event_tags",
                ]
            ),
            0.0,
            "no live headlines",
        )
    news_df = pd.DataFrame(rows)
    overall = float(news_df["sentiment_score"].mean()) if not news_df.empty else 0.0
    top_keywords = (
        pd.Series(keywords).value_counts().head(8).index.tolist() if keywords else ["market"]
    )
    return news_df, overall, ", ".join(top_keywords)


def train_models(features_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feature_cols = [
        "ret_1d",
        "ret_5d",
        "ma_gap_10_20",
        "vol_20",
        "rsi_14",
        "volume_z",
        "macd_hist",
        "bb_percent_b",
        "bb_width",
        "atr_pct",
        "vwap_gap",
        "stoch_k",
        "adx_14",
    ]
    model_df = features_df.dropna(subset=feature_cols + ["target_up_5d"]).copy()
    if len(model_df) < 90 or model_df["target_up_5d"].nunique() < 2:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    split = int(len(model_df) * 0.72)
    train = model_df.iloc[:split]
    test = model_df.iloc[split:]
    x_train = train[feature_cols]
    y_train = train["target_up_5d"]
    x_test = test[feature_cols]
    y_test = test["target_up_5d"]

    models = {
        "Technical Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=220, min_samples_leaf=7, random_state=7
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=11),
    }
    metrics = []
    prediction_rows = []
    latest_x = model_df[feature_cols].tail(1)

    for name, model in models.items():
        model.fit(x_train, y_train)
        prob = model.predict_proba(x_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        latest_prob = float(model.predict_proba(latest_x)[:, 1][0])
        acc = float(accuracy_score(y_test, pred))
        precision = float(precision_score(y_test, pred, zero_division=0))
        brier = float(brier_score_loss(y_test, prob))
        score = max(0.01, acc * (1 - brier))
        metrics.append(
            {
                "model": name,
                "validation_accuracy": round(acc, 3),
                "precision_when_bullish": round(precision, 3),
                "brier_loss": round(brier, 3),
                "latest_up_probability": round(latest_prob, 3),
                "evolution_score": score,
                "status": "Keep" if acc >= 0.52 else "Watch / down-weight",
            }
        )
        for idx, row in test.assign(prob_up=prob, pred_up=pred).iterrows():
            prediction_rows.append(
                {
                    "Date": row["Date"],
                    "model": name,
                    "actual_up": int(row["target_up_5d"]),
                    "prob_up": float(row["prob_up"]),
                    "pred_up": int(row["pred_up"]),
                }
            )

    metrics_df = pd.DataFrame(metrics)
    metrics_df["dynamic_weight"] = metrics_df["evolution_score"] / metrics_df[
        "evolution_score"
    ].sum()
    metrics_df["dynamic_weight"] = metrics_df["dynamic_weight"].round(3)
    technical_ensemble_prob = float(
        (metrics_df["latest_up_probability"] * metrics_df["dynamic_weight"]).sum()
    )
    latest_news_score = float(pd.to_numeric(features_df.get("news_score", pd.Series([0.0])), errors="coerce").fillna(0.0).tail(1).iloc[0])
    clipped_probability = float(np.clip(technical_ensemble_prob, 0.01, 0.99))
    technical_log_odds = math.log(clipped_probability / (1.0 - clipped_probability))
    ensemble_prob = float(1.0 / (1.0 + math.exp(-(technical_log_odds + latest_news_score * 0.70))))
    ensemble_df = pd.DataFrame(
        {
            "item": ["Weighted ensemble probability", "Technical-only probability", "Current news NLP overlay", "Best current model"],
            "value": [
                f"{ensemble_prob:.1%}",
                f"{technical_ensemble_prob:.1%}",
                f"{latest_news_score:+.3f}",
                metrics_df.sort_values("dynamic_weight", ascending=False).iloc[0]["model"],
            ],
        }
    )
    return metrics_df.drop(columns=["evolution_score"]), pd.DataFrame(prediction_rows), ensemble_df


def risk_label(prob_up: float, vol: float, rsi: float) -> tuple[str, str]:
    if vol > 0.45 or rsi > 75 or rsi < 25:
        return "High", "Volatility or RSI is in an extreme zone; reduce exposure or wait for confirmation."
    if prob_up >= 0.58 and vol < 0.35:
        return "Constructive", "The model ensemble is constructive; use position sizing and stops."
    if prob_up <= 0.43:
        return "Defensive", "Upside probability is low; observe, reduce exposure, or wait for a clearer signal."
    return "Neutral", "Signal strength is not high enough; use small size or stay flat."

def ensemble_probability(ensemble: pd.DataFrame) -> float:
    if ensemble.empty:
        return 0.5
    value = str(ensemble.iloc[0]["value"]).strip().strip("%")
    return float(value) / 100


def tradingview_iframe(symbol_text: str, height: int = 520, locale: str = "en", cache_key: int | None = None):
    params = {
        "symbol": symbol_text or "NASDAQ:AAPL",
        "interval": "60",
        "theme": "light",
        "style": "1",
        "locale": locale,
        "timezone": "America/New_York",
        "session": "extended",
        "toolbar_bg": "#f1f3f6",
        "hide_top_toolbar": "0",
        "hide_side_toolbar": "0",
        "allow_symbol_change": "1",
    }
    if cache_key is not None:
        params["_refresh"] = str(cache_key)
    src = (
        "https://s.tradingview.com/widgetembed/?"
        + urllib.parse.urlencode(params)
    )
    return ui.tags.iframe(
        src=src,
        style=f"width: 100%; height: {height}px; border: 1px solid rgba(46, 255, 151, .22); border-radius: 8px; background: #07110c;",
    )


def tradingview_exchange_symbol(raw_symbol: str) -> str:
    raw_value = str(raw_symbol or "TSLA").strip().upper()
    if ":" in raw_value:
        _, raw_value = raw_value.split(":", 1)
    return normalize_symbol(raw_value)


def market_judgment_from_frames(opportunities: pd.DataFrame, notable: pd.DataFrame) -> str:
    if opportunities.empty and notable.empty:
        return "Waiting for AI intelligence refresh. The app will combine latest news, K-line signals, evolved model weights, and paper portfolio validation."
    if not opportunities.empty:
        long_count = int((opportunities["selected_side"] == "LONG").sum())
        short_count = int((opportunities["selected_side"] == "SHORT").sum())
        avg_score = float(opportunities["score"].mean())
        top = opportunities.head(1).iloc[0]
        tone = "risk-on / long-biased" if long_count > short_count else "defensive / short-biased" if short_count > long_count else "balanced"
        return (
            f"Current AI tone is {tone}. The watchlist shows {long_count} long candidates and {short_count} short candidates "
            f"with average opportunity score {avg_score:.2f}. Top candidate: {top['symbol']} {top['selected_side']} "
            f"because {top['rationale']}"
        )
    high_alerts = 0 if notable.empty or "alert_level" not in notable else int((notable["alert_level"] == "High").sum())
    watch_alerts = 0 if notable.empty or "alert_level" not in notable else int((notable["alert_level"] == "Watch").sum())
    return f"AI notable-data monitor is active with {high_alerts} high alerts and {watch_alerts} watch alerts. Build AI portfolios for trade ideas."


def market_judgment_cn(opportunities: pd.DataFrame, notable: pd.DataFrame) -> str:
    if opportunities.empty and notable.empty:
        return "尚未生成 AI 扫描结果。系统将结合新闻、K 线信号、进化模型权重和模拟组合验证。"
    if not opportunities.empty:
        long_count = int((opportunities["selected_side"] == "LONG").sum())
        short_count = int((opportunities["selected_side"] == "SHORT").sum())
        avg_score = float(opportunities["score"].mean())
        top = opportunities.head(1).iloc[0]
        tone = "偏多" if long_count > short_count else "偏防御/可做空" if short_count > long_count else "多空均衡"
        return (
            f"当前 AI 语气为{tone}。扫描范围内有 {long_count} 个做多候选和 {short_count} 个做空候选，"
            f"平均机会分数为 {avg_score:.2f}。最高候选：{top['symbol']} {zh_action(top['selected_side'])}。"
        )
    high_alerts = 0 if notable.empty or "alert_level" not in notable else int((notable["alert_level"] == "High").sum())
    watch_alerts = 0 if notable.empty or "alert_level" not in notable else int((notable["alert_level"] == "Watch").sum())
    return f"AI 重要数据监控已运行：{high_alerts} 个高等级预警，{watch_alerts} 个观察预警。请生成 AI 组合以获得交易想法。"


def zh_reason(text: str) -> str:
    replacements = {
        "Agent vote is net bullish and model probability supports it.": "Agent 投票净偏多，模型概率支持该方向。",
        "Agent vote is net bearish and model probability supports it.": "Agent 投票净偏空，模型概率支持该方向。",
        "Short/medium momentum is positive and ADX supports trend strength.": "短中期动量为正，ADX 支持趋势强度。",
        "Short/medium momentum is negative and ADX supports trend strength.": "短中期动量为负，ADX 支持趋势强度。",
        "MA trend stack, MACD, and VWAP are bullish.": "均线结构、MACD 和 VWAP 偏多。",
        "MA trend stack, MACD, and VWAP are bearish.": "均线结构、MACD 和 VWAP 偏空。",
        "No long/short agent produced an actionable signal.": "当前没有 agent 产生可执行的多空信号。",
        "Trend indicators are mixed.": "趋势指标多空混合。",
        "RSI, Bollinger %B, and stochastic show oversold conditions.": "RSI、Bollinger %B 和随机指标显示超卖。",
        "RSI, Bollinger %B, and stochastic show overbought conditions.": "RSI、Bollinger %B 和随机指标显示超买。",
        "Reversion indicators are neutral.": "均值回归指标处于中性。",
        "Price broke the 20-bar high with volume and MACD confirmation.": "价格突破 20 根 K 线高点，并得到成交量和 MACD 确认。",
        "Price broke the 20-bar low with volume and MACD confirmation.": "价格跌破 20 根 K 线低点，并得到成交量和 MACD 确认。",
        "No confirmed range breakout.": "当前没有得到确认的区间突破。",
        "Momentum or ADX is not aligned enough.": "动量或 ADX 尚未形成足够一致的信号。",
        "Aggregate news sentiment is materially positive.": "综合新闻情绪明显偏多。",
        "Aggregate news sentiment is materially negative.": "综合新闻情绪明显偏空。",
        "News sentiment is mixed or neutral.": "新闻情绪多空混合或处于中性。",
        "Event/news, volatility, or ATR risk is elevated.": "事件、新闻、波动率或 ATR 风险升高。",
        "No major event-risk block and model is constructive.": "没有重大事件风险阻碍，模型判断偏积极。",
        "No decisive event-risk signal.": "当前没有明确的事件风险信号。",
        "Realized volatility or ATR is above risk threshold.": "已实现波动率或 ATR 高于风险阈值。",
        "Volatility is controlled and model is mildly bullish.": "波动率可控，模型轻度偏多。",
        "Volatility is controlled and model is mildly bearish.": "波动率可控，模型轻度偏空。",
        "Volatility does not support aggressive exposure.": "当前波动率不支持激进仓位。",
        "Multiple risk agents advise reducing exposure.": "多个风险 Agent 建议降低敞口。",
        "Agents are mixed; no high-conviction consensus.": "各 Agent 意见分化，尚未形成高置信度共识。",
        "Not enough market history yet.": "市场历史数据暂时不足。",
    }
    return replacements.get(str(text), str(text))


def zh_agent(text: str) -> str:
    return {
        "Trend Agent": "趋势 Agent",
        "Mean Reversion Agent": "均值回归 Agent",
        "Breakout Agent": "突破 Agent",
        "Momentum Agent": "动量 Agent",
        "News Sentiment Agent": "新闻情绪 Agent",
        "Event Risk Agent": "事件风险 Agent",
        "Volatility Risk Agent": "波动风险 Agent",
        "Meta Ensemble Agent": "综合决策 Agent",
    }.get(str(text), str(text))


def zh_action(text: str) -> str:
    mapping = {
        "Simulated Buy / Long": "模拟买入 / 做多",
        "Simulated Sell Short": "模拟卖空 / 做空",
        "Hold / No trade": "持有 / 不交易",
        "LONG": "做多",
        "SHORT": "做空",
        "HOLD": "持有 / 观望",
        "OPEN_LONG": "建立多头",
        "OPEN_SHORT": "建立空头",
        "REDUCE_RISK": "降低风险敞口",
        "FLAT": "空仓",
    }
    return mapping.get(str(text), str(text))


def zh_order_style(text: str) -> str:
    mapping = {
        "Limit order idea": "限价单想法",
        "Marketable limit idea": "可成交限价单想法",
    }
    return mapping.get(str(text), str(text))


def zh_portfolio_role(text: str) -> str:
    mapping = {
        "News-driven tactical idea": "新闻驱动战术机会",
        "Momentum allocation": "动量配置",
        "Hedge / downside expression": "对冲 / 下行表达",
        "Core simulated allocation": "核心模拟配置",
    }
    return mapping.get(str(text), str(text))


def zh_risk_note(text: str) -> str:
    mapping = {
        "Short simulations can lose more than expected; keep small and review often.": "做空模拟可能出现超预期亏损，仓位应小，并频繁复核。",
        "High-conviction simulation, still requires stop and position sizing.": "高置信度模拟，但仍需要止损和仓位控制。",
        "Moderate signal; wait for confirmation or use smaller simulated size.": "中等强度信号，建议等待确认或使用更小模拟仓位。",
    }
    return mapping.get(str(text), str(text))


def zh_portfolio_name(text: str) -> str:
    mapping = {
        "AI Growth Portfolio": "AI 成长组合",
        "AI Defensive Portfolio": "AI 防御组合",
        "AI Long/Short Portfolio": "AI 多空组合",
        "AI News-Driven Portfolio": "AI 新闻驱动组合",
        "AI Momentum Portfolio": "AI 动量组合",
        "AI Risk-Control Portfolio": "AI 风控组合",
    }
    return mapping.get(str(text), str(text))


def zh_profile(text: str) -> str:
    mapping = {
        "Favors high-conviction long ideas with constructive momentum.": "偏好高置信度、动量结构较好的做多机会。",
        "Keeps exposure lower and favors cleaner risk/reward setups.": "降低敞口，偏好风险收益更清晰的机会。",
        "Can hold simulated long and short positions at the same time.": "可以同时持有模拟做多和模拟做空仓位。",
        "Prioritizes names where news and event tone changed the score.": "优先关注新闻和事件情绪显著改变评分的股票。",
        "Prioritizes trend, breakout, and relative strength signals.": "优先关注趋势、突破和相对强度信号。",
        "Cuts size when volatility, disagreement, or drawdown risk rises.": "当波动、分歧或回撤风险上升时降低仓位。",
    }
    return mapping.get(str(text), str(text))


def zh_direction(text: str) -> str:
    value = str(text)
    value = value.replace("waiting", "等待中")
    value = value.replace("long candidates", "个做多候选")
    value = value.replace("short candidates", "个做空候选")
    value = value.replace("long", "做多")
    value = value.replace("short", "做空")
    return value


def zh_market_source(text: str) -> str:
    value = str(text or "")
    replacements = {
        "Schwab WebSocket": "Schwab 实时流",
        "Schwab REST fallback": "Schwab REST 降级行情",
        "Multi-source news providers": "多来源新闻数据",
        "Waiting for refresh": "等待刷新",
        "No active market data provider": "暂无可用行情数据源",
    }
    for source, translated in replacements.items():
        value = value.replace(source, translated)
    return value


def zh_dynamic_message(text: str) -> str:
    value = str(text or "")
    exact = {
        "Click Refresh data or Run AI scan to load live news.": "点击“刷新数据”或“运行 AI 扫描”以加载实时新闻。",
        "Market universe scan is ready.": "市场范围扫描已就绪。",
        "AI evolution engine is ready. Run a cycle to update model weights.": "AI 进化引擎已就绪。运行一次进化周期即可更新模型权重。",
        "Run GPT analysis after refreshing market intelligence.": "刷新市场信息后，可运行 GPT 市场分析。",
        "Schwab read-only account view is ready. Click refresh to load balances, positions, and recent orders.": "Schwab 只读账户页面已就绪。点击刷新即可加载余额、持仓和近期订单。",
        "No current evolution predictions yet.": "暂无当前进化模型预测。",
        "No prediction memory yet.": "暂无预测历史记录。",
        "No index data loaded yet.": "暂未加载指数数据。",
        "Not enough data to train models.": "数据不足，暂时无法训练模型。",
        "No ensemble output yet.": "暂无集成模型输出。",
        "No active market data provider": "暂无可用行情数据源",
        "Waiting for refresh": "等待刷新",
        "Authenticated and streaming shared Schwab equity quotes.": "已通过 Schwab 验证，正在接收共享股票实时报价。",
        "Shared Schwab REST fallback is serving the latest available quotes.": "当前由共享 Schwab REST 降级通道提供最新可用报价。",
        "No symbols are currently subscribed for live quotes.": "当前没有需要订阅实时行情的股票。",
        "Margin simulation is ready.": "保证金模拟已就绪。",
        "User manual paper order": "用户自主模拟订单",
        "No validation records yet.": "暂无验证记录。",
        "No paper agent trades yet. Run AI paper trading to build validation history.": "暂无 AI 策略模拟交易。请先运行 AI 模拟交易以积累验证记录。",
        "No AI portfolio paper trades yet. Build and apply a portfolio plan first.": "暂无 AI 组合模拟交易。请先构建并应用组合计划。",
        "No evolution prediction memory yet. Run AI intelligence or evolution cycles first.": "暂无进化模型预测记录。请先运行 AI 市场分析或进化周期。",
        "Evolution predictions exist, but none have reached their validation horizon yet.": "已有进化模型预测，但目前还没有预测达到验证期限。",
        "All AI agent paper trades, realized plus unrealized.": "全部 AI 策略模拟交易，包括已实现和未实现盈亏。",
        "AI portfolio manager paper positions.": "AI 组合管理器建立的模拟持仓。",
        "Current simulated agent exposure.": "当前 AI 策略模拟敞口。",
        "Current simulated portfolio exposure.": "当前 AI 组合模拟敞口。",
        "Current paper portfolio holdings.": "当前模拟组合持仓。",
        "Simulated market exposure.": "模拟市场敞口。",
        "Realized plus unrealized paper P&L.": "模拟交易的已实现与未实现盈亏合计。",
        "Weighted output from model table.": "模型表中各模型的加权输出。",
        "Mean reversion and risk input.": "均值回归和风险判断输入。",
        "Trend-following input.": "趋势跟随判断输入。",
        "Will connect through Schwab/FMP/another calendar source later.": "后续将通过 Schwab、FMP 或其他财经日历数据源连接。",
        "Rate-sensitive stocks should be monitored through a calendar API before production.": "正式发布前，应通过财经日历 API 监控利率敏感股票。",
        "Macro surprises can move rates and financial stocks.": "宏观数据意外可能推动利率和金融股波动。",
        "Triggered through news NLP keywords such as SEC, FINRA, lawsuit, investigation.": "通过 SEC、FINRA、诉讼、调查等新闻 NLP 关键词触发。",
    }
    if value in exact:
        return exact[value]
    replacements = {
        "active sources": "个有效来源",
        "failed": "失败",
        "all market data providers": "全部行情数据源",
        "all news providers": "全部新闻数据源",
        "No live news provider returned data": "暂无新闻数据源返回实时内容",
        "Scan complete": "扫描完成",
        "symbols": "只股票",
        "errors": "个错误",
        "Live order submitted": "真实订单已提交",
        "Live order failed": "真实订单提交失败",
        "Automatic AI paper liquidation closed": "AI 模拟自动平仓已关闭",
        "positions after a maintenance margin deficit.": "个仓位，原因是维持保证金不足。",
        " closed paper trades.": " 笔已平仓模拟交易。",
        " resolved evolution predictions.": " 条已验证的进化模型预测。",
        " closed portfolio trades.": " 笔已平仓组合交易。",
        "Last candle:": "最新 K 线：",
        " rows loaded": " 行数据已加载",
        "weight ": "权重 ",
        "score=": "分数=",
        "keywords=": "关键词=",
    }
    for source, translated in replacements.items():
        value = value.replace(source, translated)
    return value


def zh_alert_level(text: str) -> str:
    return {
        "High": "高",
        "Watch": "观察",
        "Normal": "正常",
        "Low": "低",
    }.get(str(text), str(text))


def user_visible_ai_trades(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty or "portfolio" not in trades.columns:
        return trades
    return trades[~trades["portfolio"].fillna("").astype(str).eq("Legacy AI Portfolio")].copy()


def market_session_status(now: datetime | None = None) -> dict[str, str]:
    eastern = ZoneInfo("America/New_York")
    current = now.astimezone(eastern) if now else datetime.now(eastern)
    minutes = current.hour * 60 + current.minute
    weekday = current.weekday()
    if weekday >= 5:
        state = "Closed"
        note = "US equity market is closed for the weekend."
    elif 9 * 60 + 30 <= minutes < 16 * 60:
        state = "Regular open"
        note = "Regular US equity trading is open. P&L can move when quotes update."
    elif 4 * 60 <= minutes < 9 * 60 + 30:
        state = "Pre-market"
        note = "Pre-market data is available for analysis. Simulated positions stay valued at the prior official close."
    elif 16 * 60 <= minutes < 20 * 60:
        state = "After-hours"
        note = "After-hours data is available for analysis. AI portfolios stay valued at the 4:00 PM official close."
    else:
        state = "Closed"
        note = "US equity market is closed. Simulated P&L stays fixed at the latest official close."
    return {"state": state, "time": current.strftime("%Y-%m-%d %H:%M:%S %Z"), "note": note}


def app_ui(request):
    token = session_token(request)
    account = SITE_ACCOUNTS.current(token)
    admin = bool(account and account.is_admin)
    lang = "zh" if request.query_params.get("lang") == "zh" else "en"
    return ui.page_fluid(*app_layout(bool(account), admin, lang), title="AI Market Advisor")


def app_layout(signed_in: bool, admin: bool, lang: str):
    return (
    ui.tags.style(
        """
        body { background: #050807; color: #e7f8ee; }
        .container-fluid { max-width: 1480px; }
        .navbar { box-shadow: 0 10px 32px rgba(0, 255, 132, 0.12); border-radius: 0 0 12px 12px; margin-bottom: 22px; border: 1px solid rgba(46, 255, 151, .18); }
        .navbar-brand { font-weight: 760; letter-spacing: .01em; }
        .nav-link { font-weight: 620; }
        .top-shell { display: flex; justify-content: space-between; gap: 16px; align-items: flex-start; margin-top: 4px; }
        .language-picker { min-width: 150px; max-width: 180px; }
        .language-picker label { color: #8bb69e; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
        .metric-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
        .metric { background: linear-gradient(180deg, #0d1712 0%, #09100d 100%); border: 1px solid rgba(46, 255, 151, .22); border-radius: 8px; padding: 14px; min-height: 96px; box-shadow: 0 12px 34px rgba(0, 255, 132, 0.08); }
        .metric .label { color: #8bb69e; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
        .metric .value { color: #7cffb2; font-size: 25px; font-weight: 720; margin-top: 8px; }
        .metric .hint { color: #91a99b; font-size: 13px; margin-top: 4px; }
        .muted { color: #8aa394; }
        .small { font-size: 12px; }
        .card { background: linear-gradient(180deg, #0d1712 0%, #08110d 100%); color: #e7f8ee; border-radius: 8px; border: 1px solid rgba(46, 255, 151, .18); box-shadow: 0 14px 38px rgba(0, 255, 132, 0.08); overflow: visible; }
        .card-body, .bslib-card .card-body { overflow: visible !important; }
        .card h4, .card h5 { color: #e7f8ee; font-weight: 720; }
        .app-subtitle { color: #90aa9b; max-width: 980px; margin-bottom: 16px; }
        .section-note { color: #8aa394; font-size: 13px; margin-top: -4px; margin-bottom: 12px; }
        h2 { font-weight: 780; margin-top: 4px; }
        h4 { margin-top: 18px; font-weight: 720; }
        .btn-primary { background: #16a34a; border-color: #16a34a; color: #03130a; font-weight: 750; }
        .btn-primary:hover { background: #22c55e; border-color: #22c55e; color: #03130a; }
        .btn-danger { font-weight: 650; }
        .btn-secondary { background: #102019; border-color: rgba(46, 255, 151, .30); color: #dff7e8; font-weight: 720; }
        .btn-secondary:hover { background: #173326; border-color: #22c55e; color: #ffffff; }
        input, textarea, select, .form-control, .form-select { background: #07110c !important; color: #e7f8ee !important; border-color: rgba(46, 255, 151, .25) !important; }
        .selectize-control { margin-bottom: 0; }
        .selectize-input { min-height: 38px; background: #07110c !important; color: #e7f8ee !important; border: 1px solid rgba(46, 255, 151, .25) !important; box-shadow: none !important; display: flex; align-items: center; }
        .selectize-input input { color: #e7f8ee !important; height: auto !important; }
        .selectize-input > div, .selectize-input .item { background: rgba(34, 197, 94, .16) !important; color: #e7f8ee !important; border: 1px solid rgba(46, 255, 151, .22) !important; border-radius: 6px !important; padding: 2px 7px !important; }
        .selectize-dropdown { background: #07110c !important; color: #e7f8ee !important; border: 1px solid rgba(46, 255, 151, .28) !important; box-shadow: 0 16px 40px rgba(0, 0, 0, .45) !important; }
        .selectize-dropdown .option, .selectize-dropdown .optgroup-header { color: #e7f8ee !important; padding: 8px 10px !important; }
        .selectize-dropdown .active { background: rgba(34, 197, 94, .18) !important; color: #7cffb2 !important; }
        .selectize-dropdown .optgroup-header { color: #8aa394 !important; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
        .control-grid { display: grid; grid-template-columns: minmax(130px, .75fr) minmax(300px, 1.55fr) minmax(220px, 1fr) minmax(180px, .9fr) minmax(170px, .8fr) minmax(190px, .9fr); gap: 16px; align-items: end; width: 100%; }
        .control-grid > div, .portfolio-controls > div { min-width: 0; }
        .control-grid .form-group, .control-grid .mb-3 { margin-bottom: 0 !important; }
        .control-grid .btn { width: 100%; min-height: 38px; }
        .control-grid input, .control-grid select { height: 38px; }
        .control-actions { display: grid; grid-template-columns: 1fr; gap: 10px; }
        .control-help { color: #8aa394; font-size: 12px; margin: 10px 0 0 0; }
        .symbol-guard { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; color: #8aa394; font-size: 12px; margin-top: 10px; }
        .symbol-guard .ok { color: #7cffb2; border: 1px solid rgba(46, 255, 151, .22); background: rgba(34, 197, 94, .10); border-radius: 999px; padding: 4px 8px; }
        .symbol-guard .warn { color: #ffb4b4; border: 1px solid rgba(255, 123, 123, .25); background: rgba(255, 123, 123, .08); border-radius: 999px; padding: 4px 8px; }
        .irs { min-width: 0; }
        .news-feed { display: grid; gap: 12px; }
        .news-item { padding: 13px 14px; border: 1px solid rgba(46, 255, 151, .16); border-radius: 8px; background: #07110c; }
        .news-item a { color: #7cffb2; font-weight: 720; text-decoration: none; }
        .news-item a:hover { text-decoration: underline; }
        .news-rail .news-item { padding: 10px 11px; }
        .news-rail .news-explain { display: none; }
        .news-rail a { font-size: 13px; }
        .news-meta { color: #8aa394; font-size: 12px; margin-top: 5px; }
        .news-explain { color: #c3d8ca; margin-top: 8px; font-size: 13px; }
        .home-grid { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 14px; align-items: start; }
        .market-summary-grid { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(320px, .75fr); gap: 14px; align-items: stretch; }
        .right-rail { display: grid; gap: 14px; }
        .price-strip { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; margin-bottom: 14px; }
        .price-tile { border: 1px solid rgba(46, 255, 151, .18); background: #07110c; border-radius: 8px; padding: 10px 12px; }
        .price-tile .sym { color: #8aa394; font-size: 12px; font-weight: 720; }
        .price-tile .px { color: #e7f8ee; font-size: 18px; font-weight: 780; }
        .price-tile .chg.pos { color: #7cffb2; }
        .price-tile .chg.neg { color: #ff7b7b; }
        .rail-link { display: block; margin-top: 12px; color: #7cffb2; font-weight: 760; text-decoration: none; }
        .rail-link:hover { text-decoration: underline; }
        .watch-row { display: grid; grid-template-columns: 1fr auto auto; gap: 10px; padding: 9px 0; border-bottom: 1px solid rgba(46, 255, 151, .10); align-items: baseline; }
        .watch-row .sym { color: #e7f8ee; font-weight: 760; }
        .watch-row .last { color: #c3d8ca; font-variant-numeric: tabular-nums; }
        .watch-row .chg.pos { color: #7cffb2; }
        .watch-row .chg.neg { color: #ff7b7b; }
        .market-title { display: flex; justify-content: space-between; gap: 14px; align-items: start; margin-bottom: 10px; }
        .market-title .big-symbol { color: #e7f8ee; font-size: 18px; font-weight: 780; }
        .market-title .big-price { color: #7cffb2; font-size: 30px; font-weight: 820; }
        .data-source { display: inline-flex; align-items: center; gap: 6px; margin-top: 7px; color: #8aa394; font-size: 11px; }
        .data-source::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: #42d879; box-shadow: 0 0 0 4px rgba(66,216,121,.10); }
        .signal-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
        .signal-card { border: 1px solid rgba(46, 255, 151, .18); background: #07110c; border-radius: 8px; padding: 12px; }
        .signal-card .k { color: #8aa394; font-size: 12px; text-transform: uppercase; }
        .signal-card .v { color: #7cffb2; font-size: 22px; font-weight: 760; margin-top: 4px; }
        .signal-card .n { color: #c3d8ca; font-size: 13px; margin-top: 4px; }
        .signal-card .explain { color: #8fb8a2; font-size: 12px; line-height: 1.42; margin-top: 9px; padding-top: 9px; border-top: 1px solid rgba(46, 255, 151, .10); }
        .signal-card .explain strong { color: #e7f8ee; }
        .technical-read { display: grid; grid-template-columns: minmax(0, .9fr) minmax(0, 1.1fr); gap: 14px; align-items: stretch; }
        .technical-read .summary { border: 1px solid rgba(46, 255, 151, .18); background: #050b08; border-radius: 8px; padding: 14px; }
        .technical-read .summary .tone { color: #7cffb2; font-size: 24px; font-weight: 850; margin: 4px 0 8px; }
        .technical-read .summary .tone.risk { color: #ff9b9b; }
        .technical-read .summary .tone.mixed { color: #ffcd7a; }
        .technical-read .bullets { display: grid; gap: 9px; }
        .technical-read .bullet { border: 1px solid rgba(46, 255, 151, .12); background: #07110c; border-radius: 8px; padding: 10px 12px; color: #c3d8ca; line-height: 1.4; }
        .technical-read .bullet strong { color: #e7f8ee; }
        .portfolio-hero { display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(320px, .85fr); gap: 14px; align-items: stretch; margin-bottom: 14px; }
        .portfolio-controls { display: grid; grid-template-columns: repeat(3, minmax(190px, 1fr)); gap: 12px; align-items: end; }
        .builder-control-grid { align-items: start; column-gap: 12px; row-gap: 10px; }
        .builder-control-grid > .form-group, .builder-control-grid > .mb-3,
        .scanner-control-grid > .form-group, .scanner-control-grid > .mb-3 { margin-bottom: 0 !important; min-width: 0; }
        .builder-control-grid label, .scanner-control-grid label { min-height: 24px; display: flex; align-items: end; margin-bottom: 6px; }
        .builder-control-grid input:not([type="checkbox"]), .builder-control-grid select,
        .scanner-control-grid input:not([type="checkbox"]), .scanner-control-grid select { min-height: 38px; }
        .builder-control-grid > .short-toggle { grid-column: 1 / -1; min-height: 34px; padding: 3px 0; border-top: 1px solid rgba(46, 255, 151, .12); }
        .scanner-section-head { display: flex; justify-content: space-between; align-items: center; gap: 14px; margin: 5px 0; }
        .control-section-title { color: #e7f8ee; font-size: 14px; font-weight: 760; }
        .scanner-section-head .btn { width: min(100%, 230px); min-height: 38px; flex: 0 0 auto; }
        .scanner-control-grid { display: grid; grid-template-columns: minmax(210px, 1.2fr) repeat(3, minmax(150px, 1fr)); column-gap: 12px; row-gap: 8px; align-items: end; }
        .scanner-control-grid > .short-toggle { min-height: 38px; align-items: center; padding-bottom: 0; overflow: hidden; }
        .form-check { display: flex; align-items: center; gap: 10px; min-height: 38px; margin: 0; padding-left: 0; }
        .form-check-input { position: static !important; margin: 0 !important; width: 44px !important; height: 24px !important; cursor: pointer; border: 1px solid rgba(46, 255, 151, .35) !important; background-color: #050b08 !important; flex: 0 0 auto; }
        .form-check-input:checked { background-color: #16a34a !important; border-color: #22c55e !important; }
        .form-check-label { cursor: pointer; color: #e7f8ee; }
        .short-toggle { display: flex; align-items: center; gap: 10px; min-height: 36px; white-space: normal; min-width: 0; }
        .short-toggle .form-group, .short-toggle .mb-3, .short-toggle .form-check { margin-bottom: 0 !important; width: auto !important; flex: 0 0 auto; }
        .short-toggle-label { color: #e7f8ee; font-weight: 650; white-space: normal; overflow-wrap: anywhere; line-height: 1.25; min-width: 0; }
        .symbol-guard > .muted { flex-basis: 100%; line-height: 1.45; margin-top: 2px; }
        .portfolio-action-row { display: grid; grid-template-columns: minmax(260px, 1fr); gap: 12px; margin-top: 12px; }
        .portfolio-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; align-items: stretch; }
        .portfolio-card { border: 1px solid rgba(46, 255, 151, .20); background: linear-gradient(180deg, #0d1712 0%, #07110c 100%); border-radius: 8px; padding: 14px; min-height: 430px; display: flex; flex-direction: column; box-shadow: 0 14px 38px rgba(0, 255, 132, 0.08); }
        .portfolio-card .title { color: #e7f8ee; font-size: 18px; font-weight: 800; }
        .portfolio-card .profile { color: #8aa394; font-size: 13px; min-height: 38px; margin-top: 5px; }
        .portfolio-stat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 12px; }
        .portfolio-stat { border: 1px solid rgba(46, 255, 151, .12); background: #050b08; border-radius: 8px; padding: 9px; }
        .portfolio-stat .k { color: #8aa394; font-size: 11px; text-transform: uppercase; }
        .portfolio-stat .v { color: #e7f8ee; font-size: 15px; font-weight: 760; margin-top: 3px; }
        .portfolio-view { color: #c3d8ca; margin-top: 12px; font-size: 13px; line-height: 1.42; }
        .allocation-list { min-height: 76px; max-height: 92px; overflow-y: auto; }
        .portfolio-reason { min-height: 44px; }
        .pnl-spark { margin-top: 12px; border: 1px solid rgba(46, 255, 151, .12); background: #050b08; border-radius: 8px; padding: 9px; }
        .pnl-spark .spark-head { display: flex; justify-content: space-between; gap: 8px; color: #8aa394; font-size: 11px; text-transform: uppercase; margin-bottom: 6px; }
        .pnl-spark svg { width: 100%; height: 52px; display: block; }
        .pnl-spark .spark-line { stroke-linecap: round; stroke-linejoin: round; }
        .pnl-spark .spark-line.pos { stroke: #7cffb2; }
        .pnl-spark .spark-line.neg { stroke: #ff7b7b; }
        .live-heartbeat { display: inline-flex; align-items: center; gap: 7px; color: #7cffb2; font-size: 11px; font-weight: 760; letter-spacing: .04em; }
        .live-heartbeat::before { content: ""; width: 7px; height: 7px; border-radius: 999px; background: #22c55e; box-shadow: 0 0 0 rgba(34,197,94,.55); animation: livePulse 1s infinite; }
        .feed-badge { display: inline-flex; align-items: center; justify-content: center; min-width: 58px; padding: 3px 7px; border-radius: 999px; border: 1px solid rgba(46,255,151,.28); font-size: 11px; font-weight: 800; letter-spacing: 0; }
        .feed-badge.live { color: #7cffb2; background: rgba(34,197,94,.10); }
        .feed-badge.stale { color: #ffcd7a; border-color: rgba(250,204,21,.34); background: rgba(250,204,21,.08); }
        .feed-badge.offline { color: #ff9b9b; border-color: rgba(255,123,123,.34); background: rgba(255,123,123,.08); }
        .quote-health-row { display: grid; grid-template-columns: minmax(70px,.7fr) minmax(105px,1fr) minmax(82px,.7fr) minmax(82px,.7fr) auto; gap: 10px; align-items: center; padding: 9px 0; border-bottom: 1px solid rgba(46,255,151,.10); }
        .quote-health-row .times { color: #8fb8a2; font-size: 11px; line-height: 1.35; }
        @keyframes livePulse { 0% { box-shadow: 0 0 0 0 rgba(34,197,94,.55); opacity: 1; } 70% { box-shadow: 0 0 0 8px rgba(34,197,94,0); opacity: .75; } 100% { box-shadow: 0 0 0 0 rgba(34,197,94,0); opacity: 1; } }
        .status-row { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin-top: 10px; }
        .status-pill { border: 1px solid rgba(46, 255, 151, .16); background: #050b08; border-radius: 8px; padding: 10px 11px; }
        .status-pill .k { color: #8aa394; font-size: 11px; text-transform: uppercase; }
        .status-pill .v { color: #7cffb2; font-weight: 800; margin-top: 3px; }
        .plan-grid { display: grid; grid-template-columns: repeat(3, minmax(260px, 1fr)); gap: 12px; align-items: stretch; }
        .plan-card { border: 1px solid rgba(46, 255, 151, .18); background: #07110c; border-radius: 8px; padding: 14px; min-width: 0; overflow: hidden; }
        .plan-card .head { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 10px; align-items: start; }
        .plan-card .symbol { color: #e7f8ee; font-weight: 820; font-size: 20px; line-height: 1.1; }
        .plan-card .news-meta { overflow-wrap: anywhere; line-height: 1.25; }
        .badge { border: 1px solid rgba(46, 255, 151, .25); border-radius: 999px; padding: 3px 8px; color: #7cffb2; font-size: 12px; font-weight: 760; }
        .badge.short { color: #ff9b9b; border-color: rgba(255, 123, 123, .35); }
        .badge.neutral { color: #ffcd7a; border-color: rgba(255, 205, 122, .35); }
        .plan-scroll { max-height: 560px; overflow-y: auto; overflow-x: hidden; padding-right: 8px; }
        .plan-scroll .plan-grid { grid-template-columns: repeat(2, minmax(220px, 1fr)); }
        .holdings-scroll { display: flex; gap: 12px; overflow-x: auto; overflow-y: hidden; padding: 2px 4px 12px 2px; }
        .holdings-scroll .plan-card { flex: 0 0 260px; min-height: 245px; }
        .holdings-scroll .portfolio-stat-grid { grid-template-columns: 1fr 1fr; }
        .empty-state { border: 1px dashed rgba(46, 255, 151, .24); border-radius: 8px; padding: 18px; color: #8aa394; background: #050b08; }
        .empty-state .empty-title { color: #e7f8ee; font-size: 16px; font-weight: 760; margin-bottom: 5px; }
        .compact-status { display: flex; flex-wrap: wrap; align-items: center; gap: 9px; margin-top: 12px; padding: 10px 12px; border: 1px solid rgba(46, 255, 151, .16); background: #050b08; border-radius: 8px; color: #a9c7b5; font-size: 13px; }
        .compact-status strong { color: #7cffb2; }
        .index-context { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin: 8px 0 14px; }
        .index-context .index-item { border: 1px solid rgba(46, 255, 151, .14); background: #050b08; border-radius: 7px; padding: 9px 10px; }
        .index-context .index-item .k { color: #8aa394; font-size: 11px; }
        .index-context .index-item .v { color: #e7f8ee; font-weight: 760; margin-top: 3px; }
        .history-list { display: grid; gap: 9px; max-height: 420px; overflow-y: auto; padding-right: 4px; }
        .history-row { display: grid; grid-template-columns: minmax(145px, 1.1fr) repeat(4, minmax(80px, .7fr)); gap: 9px; align-items: center; border: 1px solid rgba(46, 255, 151, .14); background: #050b08; border-radius: 8px; padding: 11px; }
        .history-row .primary { color: #e7f8ee; font-weight: 780; }
        .history-row .secondary { color: #8aa394; font-size: 12px; margin-top: 2px; }
        .history-row .field .k { color: #8aa394; font-size: 10px; text-transform: uppercase; }
        .history-row .field .v { color: #dceee3; font-weight: 700; margin-top: 2px; }
        shiny-data-frame {
            --bs-light: #0d1712;
            --bs-dark: #e7f8ee;
            --bs-body-bg: #050b08;
            --bs-body-color: #dceee3;
            --bs-border-color: rgba(46,255,151,.18);
            --shiny-datagrid-grid-header-bgcolor: #0d1712;
            --shiny-datagrid-grid-header-gridlines-color: rgba(46,255,151,.22);
            --shiny-datagrid-grid-gridlines-color: rgba(46,255,151,.14);
            --shiny-datagrid-grid-body-hover-bgcolor: #102219;
            --shiny-datagrid-grid-body-selected-bgcolor: #123d26;
            --shiny-datagrid-grid-body-selected-color: #e7f8ee;
            --shiny-datagrid-table-cell-edit-background-color: #07110c;
            color: #dceee3;
            background: #050b08;
        }
        shiny-data-frame .shiny-data-grid, shiny-data-frame table, shiny-data-frame tbody, shiny-data-frame tr, shiny-data-frame td { background-color: #050b08 !important; color: #dceee3 !important; }
        shiny-data-frame thead, shiny-data-frame th, shiny-data-frame .row-number { background-color: #0d1712 !important; color: #a9c7b5 !important; }
        shiny-data-frame input, shiny-data-frame textarea { background: #07110c !important; color: #e7f8ee !important; border-color: rgba(46,255,151,.22) !important; }
        shiny-data-frame .shiny-data-grid > table { background: #050b08 !important; }
        shiny-data-frame .shiny-data-grid > table > caption,
        shiny-data-frame .shiny-data-grid > table + div { color: #8aa394 !important; background: #050b08 !important; }
        .shiny-output-error, .shiny-output-error-validation { color: #ff8d8d !important; background: #07110c !important; border: 1px solid rgba(255,123,123,.22); border-radius: 8px; padding: 12px; }
        .table { --bs-table-bg: #050b08; --bs-table-color: #dceee3; --bs-table-border-color: rgba(46,255,151,.16); --bs-table-striped-bg: #07110c; --bs-table-hover-bg: #102219; }
        .agent-monitor-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; max-height: 560px; overflow-y: auto; padding-right: 4px; }
        .agent-monitor-card { border: 1px solid rgba(46, 255, 151, .18); background: #07110c; border-radius: 8px; padding: 13px; min-width: 0; }
        .agent-monitor-card .head { display: flex; justify-content: space-between; gap: 10px; align-items: start; }
        .agent-monitor-card .symbol { color: #e7f8ee; font-size: 19px; font-weight: 820; }
        .agent-monitor-card .agent { color: #8aa394; font-size: 12px; margin-top: 2px; overflow-wrap: anywhere; }
        .agent-monitor-card .stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; margin-top: 11px; }
        .agent-monitor-card .stat { border: 1px solid rgba(46, 255, 151, .10); border-radius: 6px; padding: 7px; }
        .agent-monitor-card .stat .k { color: #8aa394; font-size: 10px; text-transform: uppercase; }
        .agent-monitor-card .stat .v { color: #e7f8ee; font-size: 13px; font-weight: 740; margin-top: 2px; overflow-wrap: anywhere; }
        .agent-monitor-card .reason { color: #b9d0c2; font-size: 12px; line-height: 1.4; margin-top: 10px; }
        .ai-decision-grid { display: grid; grid-template-columns: minmax(300px, .85fr) minmax(0, 1.15fr); gap: 14px; margin-top: 14px; }
        .pulse-stack { display: grid; gap: 10px; margin-top: 12px; }
        .pulse-row { display: grid; grid-template-columns: 1fr auto; gap: 12px; border-bottom: 1px solid rgba(46, 255, 151, .10); padding: 9px 0; }
        .pulse-row .k { color: #8aa394; font-size: 12px; text-transform: uppercase; }
        .pulse-row .v { color: #e7f8ee; font-weight: 780; }
        .idea-toolbar { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 12px; align-items: start; margin-bottom: 12px; width: 100%; min-width: 0; }
        .idea-toolbar > * { min-width: 0; max-width: 100%; }
        .idea-toolbar .btn { width: max-content; min-width: 138px; max-width: 100%; white-space: normal; overflow-wrap: break-word; text-align: center; justify-self: end; }
        .home-pulse-band { padding: 16px 0; margin: 14px 0; border-top: 1px solid rgba(46,255,151,.16); border-bottom: 1px solid rgba(46,255,151,.16); }
        .home-pulse-band h4 { font-size: 18px; margin-bottom: 10px; }
        .home-pulse-band .pulse-stack { grid-template-columns: repeat(4, minmax(0, 1fr)); column-gap: 24px; row-gap: 4px; margin-top: 0; }
        .home-pulse-band .pulse-row { padding: 6px 0; font-size: 13px; }
        .home-pulse-band .portfolio-view { margin-top: 8px; }
        .home-ideas-section { padding: 12px 0 18px; min-width: 0; }
        .home-ideas-section .idea-toolbar h4 { margin-bottom: 6px; }
        .home-ideas-section .idea-toolbar .section-note { margin: 0; }
        .idea-actions { display: flex; gap: 10px; align-items: start; justify-content: end; flex-wrap: wrap; }
        .idea-actions .shiny-html-output:empty { display: none; }
        .client-plan-controls { display: grid; grid-template-columns: minmax(170px, .8fr) minmax(140px, .55fr) minmax(0, 1.65fr); gap: 14px; align-items: end; margin: 12px 0; width: 100%; }
        .client-plan-controls > * { min-width: 0; max-width: 100%; }
        .client-plan-controls > :last-child { grid-column: auto; }
        .client-plan-controls > .form-group { margin-bottom: 0; }
        .client-plan-controls .form-group, .client-plan-controls textarea, .client-plan-controls input, .client-plan-controls select { width: 100%; min-width: 0; max-width: 100%; box-sizing: border-box; }
        .client-plan-controls textarea { resize: vertical; }
        .client-plan-summary { border: 1px solid rgba(46,255,151,.14); background: #050b08; border-radius: 8px; padding: 11px 13px; color: #b7d2c0; margin-bottom: 12px; line-height: 1.45; }
        .idea-card .portfolio-proof { margin-top: 9px; padding-top: 8px; border-top: 1px solid rgba(46,255,151,.12); color: #8fd8ae; font-size: 12px; line-height: 1.4; }
        .idea-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
        .idea-card { border: 1px solid rgba(46, 255, 151, .18); background: #07110c; border-radius: 8px; padding: 13px; min-height: 185px; }
        .idea-card .top { display: flex; justify-content: space-between; gap: 10px; align-items: start; }
        .idea-card .symbol { color: #e7f8ee; font-size: 22px; font-weight: 850; }
        .idea-card .action { color: #7cffb2; font-size: 13px; font-weight: 780; margin-top: 3px; }
        .idea-card .risk { color: #ffcd7a; font-size: 12px; margin-top: 8px; }
        .idea-card .reason { color: #c3d8ca; font-size: 13px; margin-top: 8px; line-height: 1.42; }
        .idea-card .meta { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 11px; }
        .idea-card .meta div { border: 1px solid rgba(46, 255, 151, .10); border-radius: 7px; padding: 7px; color: #8aa394; font-size: 12px; }
        .idea-card .meta strong { display: block; color: #e7f8ee; font-size: 14px; margin-top: 2px; }
        .home-ideas-section .idea-card { min-width: 0; }
        .home-ideas-section .idea-card .meta { grid-template-columns: repeat(3, minmax(0, 1fr)); }
        .home-ideas-section .idea-card .meta div { border: 0; border-radius: 0; padding: 0; overflow-wrap: anywhere; }
        .home-ideas-section .idea-card .portfolio-proof, .home-ideas-section .idea-card .reason { font-size: 12px; }
        .paper-apply-status { margin: 8px 0 12px; color: #ffcd7a; font-size: 13px; }
        .modal-content:has(.paper-plan-feedback) { background: #0b1510; color: #e7f8ee; border: 1px solid #285a3c; border-radius: 8px; }
        .modal-content:has(.paper-plan-feedback) .modal-header, .modal-content:has(.paper-plan-feedback) .modal-footer { border-color: #234632; }
        .modal-content:has(.paper-plan-feedback) .modal-title { font-size: 18px; line-height: 1.4; }
        .paper-plan-feedback { line-height: 1.6; overflow-wrap: anywhere; }
        .validation-kpi-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
        .validation-kpi-card { border: 1px solid rgba(46, 255, 151, .16); background: #050b08; border-radius: 8px; padding: 12px; min-height: 116px; display: flex; flex-direction: column; justify-content: space-between; }
        .validation-kpi-card .metric { color: #8aa394; font-size: 11px; text-transform: uppercase; letter-spacing: .03em; }
        .validation-kpi-card .value { color: #e7f8ee; font-size: 24px; font-weight: 820; margin-top: 6px; }
        .validation-kpi-card .note { color: #8aa394; font-size: 12px; line-height: 1.35; margin-top: 8px; }
        .trust-read { display: grid; gap: 10px; }
        .trust-read .headline { color: #e7f8ee; font-size: 16px; font-weight: 800; }
        .trust-read .copy { color: #b7d2c0; line-height: 1.45; }
        .validation-chart { border: 1px solid rgba(46, 255, 151, .12); background: #050b08; border-radius: 8px; padding: 12px; min-height: 340px; }
        .validation-chart svg { width: 100%; height: 250px; display: block; }
        .validation-chart .chart-head { display: flex; justify-content: space-between; gap: 12px; align-items: baseline; margin-bottom: 8px; }
        .validation-chart .chart-head span { color: #8aa394; font-size: 12px; text-transform: uppercase; }
        .validation-chart .chart-head strong { color: #e7f8ee; font-size: 18px; }
        .validation-list { display: grid; gap: 10px; }
        .validation-row-card { border: 1px solid rgba(46, 255, 151, .14); background: #050b08; border-radius: 8px; padding: 12px; }
        .validation-row-card .row-title { color: #e7f8ee; font-weight: 800; margin-bottom: 8px; }
        .validation-row-card .row-fields { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
        .validation-row-card .field { border: 1px solid rgba(46, 255, 151, .10); border-radius: 7px; padding: 7px; min-width: 0; }
        .validation-row-card .field .k { color: #8aa394; font-size: 10px; text-transform: uppercase; }
        .validation-row-card .field .v { color: #c3d8ca; font-size: 13px; font-weight: 650; overflow-wrap: anywhere; margin-top: 2px; }
        table { font-size: 13px; }
        @media (max-width: 900px) { .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
        @media (max-width: 1280px) { .control-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
        @media (max-width: 1100px) { .control-grid, .signal-grid, .price-strip, .portfolio-controls, .plan-grid, .idea-grid, .agent-monitor-grid, .index-context { grid-template-columns: 1fr 1fr; } .scanner-control-grid { grid-template-columns: 1fr 1fr; } .home-grid, .market-summary-grid, .portfolio-hero, .ai-decision-grid { grid-template-columns: 1fr; } .portfolio-grid { grid-template-columns: 1fr 1fr; } }
        @media (max-width: 760px) { .idea-toolbar { grid-template-columns: 1fr; } .idea-toolbar .btn { width: 100%; justify-self: stretch; } }
        @media (max-width: 760px) { .client-plan-controls, .idea-toolbar { grid-template-columns: minmax(0, 1fr); } .idea-actions { justify-content: start; } .idea-toolbar .btn { justify-self: start; } .home-pulse-band .pulse-stack { grid-template-columns: repeat(2, minmax(0, 1fr)); } .home-grid .market-title { flex-direction: column; align-items: stretch; } .home-grid .market-title .control-actions, .home-grid .market-title .shiny-input-container { width: 100%; min-width: 0; max-width: 100%; } }
        @media (max-width: 560px) { .metric-grid, .control-grid, .signal-grid, .portfolio-controls, .client-plan-controls, .scanner-control-grid, .portfolio-action-row, .portfolio-grid, .plan-grid, .status-row, .idea-grid, .agent-monitor-grid, .index-context, .history-row { grid-template-columns: 1fr; } .client-plan-controls > :last-child { grid-column: auto; } .scanner-section-head { align-items: stretch; flex-direction: column; } .scanner-section-head .btn { width: 100%; } .top-shell { flex-direction: column; } }
        """
    ),
    ui.tags.script(
        """
        document.addEventListener('click', function(event) {
          const link = event.target.closest('.navbar a.nav-link');
          if (!link) return;
          const routeValue = link.getAttribute('data-value') || link.dataset.enText || link.textContent || '';
          const label = routeValue.trim().toLowerCase()
            .replace(/&/g, 'and')
            .replace(/[^a-z0-9]+/g, '-')
            .replace(/^-|-$/g, '');
          if (label) history.replaceState(null, '', '#/' + label);
        });
        """
    ),
    ui.tags.script(
        """
        const appTranslations = {
          zh: {
            "AI Market Advisor": "AI 市场顾问",
            "Multi-symbol market intelligence, AI simulated portfolios, Schwab read-only account connectivity, and locked user-confirmed execution controls.": "多股票市场情报、AI 模拟组合、Schwab 只读账户连接，以及锁定的用户确认下单控制。",
            "Home": "首页",
            "AI Simulated Portfolios": "AI 模拟组合",
            "Build & Live": "构建与实时组合",
            "Holdings & Ideas": "持仓与交易想法",
            "Validation": "验证",
            "Manual Paper Trading": "用户模拟交易",
            "Email sign in": "邮箱登录",
            "Create account": "创建账户",
            "My account": "我的账户",
            "Technical Signals": "技术信号",
            "Watchlist Monitor": "自选股监控",
            "News Center": "新闻中心",
            "Alerts": "预警",
            "GPT Market Analysis": "GPT 市场分析",
            "TradingView Charts": "TradingView 图表",
            "Schwab Link": "Schwab 连接",
            "Admin / Developer": "开发者",
            "Market Control": "市场控制",
            "Ticker": "股票代码",
            "Watchlist": "自选股",
            "AI scan universe": "AI 扫描股票池",
            "Market universe": "市场扫描范围",
            "Add symbols": "添加股票",
            "Primary symbol": "主图股票",
            "History days": "历史天数",
            "K-line interval": "K 线周期",
            "News": "新闻",
            "Refresh data": "刷新数据",
            "Refresh chart": "刷新图表",
            "Run AI scan": "运行 AI 扫描",
            "Market Summary": "市场概览",
            "Major Watchlist": "主要自选股",
            "Notable Data": "重要数据",
            "AI Overall Market Judgment": "AI 市场综合判断",
            "AI Recommended Near-Term Paper Orders": "AI 近期模拟订单推荐",
            "AI Market Pulse": "AI 市场脉搏",
            "AI Paper Trade Ideas": "AI 模拟交易想法",
            "Generated from the current market universe. Simulation only.": "基于当前市场扫描范围生成，仅用于模拟。",
            "Customer-specific plan learned from news, K-lines, evolved models, and six AI portfolio strategies. Simulation only.": "根据新闻、K 线、进化模型和六个 AI 组合策略学习生成的客户专属方案，仅用于模拟。",
            "Total portfolio budget": "投资组合总预算",
            "Risk preference": "风险偏好",
            "Current holdings (blank means zero)": "当前持仓（留空表示持仓为零）",
            "Generate ideas": "生成想法",
            "View recommendations": "查看推荐",
            "Hot News": "热点新闻",
            "View all news": "查看全部新闻",
            "AI Portfolio Builder": "AI 组合构建器",
            "Add/hedge symbols": "添加或对冲股票",
            "Sim capital": "模拟资金",
            "Margin profile": "保证金模式",
            "Maximum leverage": "最大杠杆",
            "Max positions per AI portfolio": "每个 AI 组合最大持仓数",
            "Max position weight": "单仓最大权重",
            "Target gross exposure": "目标总敞口",
            "Min opportunity score": "最低机会分数",
            "Allow shorts": "允许做空",
            "Market scanner": "全市场扫描器",
            "Background all-market scan": "启用后台全市场扫描",
            "Symbols per batch": "每批扫描数量",
            "Batch interval (seconds)": "扫描间隔（秒）",
            "Cache freshness (hours)": "缓存有效期（小时）",
            "Scan next batch now": "立即扫描下一批",
            "Scan watchlist": "扫描自选范围",
            "AI Signal Monitor": "AI 信号监控",
            "News Monitor": "新闻监控",
            "Live News Stream": "实时新闻流",
            "Full watchlist news stream with links and AI context. Headlines open in the original news source.": "展示股票新闻链接和 AI 背景说明；点击标题可打开原始新闻来源。",
            "Scan all watchlist symbols with news, K-line, technical indicators, and evolved AI model votes.": "结合新闻、K 线、技术指标和进化模型投票扫描股票。",
            "Simulation Status": "模拟状态",
            "Build multi-symbol paper portfolios from the watchlist. These simulations do not touch the linked Schwab account.": "基于市场扫描范围构建多股票模拟组合。这些模拟不会触碰已连接的 Schwab 账户。",
            "Enable short simulations": "启用模拟做空",
            "AI Portfolio Performance": "AI 组合表现",
            "Current AI Order Ideas": "当前 AI 订单想法",
            "Current AI Paper Holdings": "当前 AI 模拟持仓",
            "Sim capital": "模拟资金",
            "Max positions": "最大持仓数",
            "Max position weight": "单仓最大权重",
            "Gross exposure limit": "总敞口上限",
            "Min opportunity score": "最低机会分数",
            "Allow simulated shorts": "允许模拟做空",
            "Build AI portfolios": "构建 AI 组合",
            "Full AI build & start simulation": "完整 AI 构建并启动模拟",
            "Manual Order Ticket": "用户模拟订单",
            "Manual Paper Account": "用户模拟账户",
            "Open Manual Positions": "用户当前模拟持仓",
            "Manual Trade History": "用户模拟交易历史",
            "Portfolio P&L Since Build": "组合构建后的盈亏",
            "Tracks each AI strategy portfolio from the latest Full AI build click. It is mark-to-market paper P&L, not final realized performance.": "从最近一次完整 AI 构建开始记录各策略组合的模拟盯市盈亏，并非最终已实现收益。",
            "Submit paper order": "提交模拟订单",
            "Symbol": "股票代码",
            "Action": "操作",
            "Quantity": "数量",
            "Starting equity": "初始资金",
            "Short locate / borrow": "做空借券",
            "Order type": "订单类型",
            "Limit / execution price": "限价 / 模拟成交价",
            "Market orders use the latest available price. Limit orders use the entered price as the simulated execution price.": "市价模拟单使用最新可用价格；限价模拟单使用用户输入的价格作为模拟成交价。",
            "Reset paper account": "重置模拟账户",
            "Practice realistic long/short paper orders with local simulated capital. No broker order is sent.": "使用本地模拟资金练习真实的做多、平仓、做空和回补操作，不会向券商发送任何订单。",
            "Market Scanner": "市场扫描器",
            "Market Scanner Settings": "市场扫描设置",
            "Portfolio uses broad-market index context and the full cached US stock universe automatically.": "AI 会自动结合主要市场指数，并从已缓存的全部美股范围中选择组合标的。",
            "AI Portfolio Performance": "AI 组合表现",
            "Current AI Order Ideas": "当前 AI 订单想法",
            "Current AI Paper Holdings": "当前 AI 模拟持仓",
            "Language": "语言",
            "Risk Mode": "风险模式",
            "Last Close": "上一交易日收盘",
            "Previous Close": "上一交易日收盘",
            "5D Return": "5日收益",
            "Ensemble Up Prob": "集成上涨概率",
            "AI Agent Signals": "AI 智能体信号",
            "AI Agent Validation": "AI 智能体验证",
            "AI Evolution": "AI 进化",
            "AI Opportunity Debug": "AI 机会调试",
            "AI Paper Trading": "AI 模拟交易",
            "AI Portfolio Validation": "AI 组合验证",
            "Agent Trust Scores": "智能体可信度评分",
            "Analyze with GPT": "使用 GPT 分析",
            "Backtest": "回测",
            "Balances": "账户余额",
            "Bias Score": "偏向评分",
            "Bootstrap bars": "重采样 K 线数",
            "Connection Status": "连接状态",
            "Cumulative Paper P&L": "累计模拟盈亏",
            "Cumulative validation P&L": "累计验证盈亏",
            "Current Draft": "当前订单草稿",
            "Data Health": "数据健康状态",
            "Event Risk": "事件风险",
            "Evolution Model Validation": "进化模型验证",
            "Evolved Ensemble Decision": "进化集成决策",
            "Execution Boundary": "执行边界",
            "Famous Stocks": "热门股票",
            "GPT Client Analysis": "GPT 市场解读",
            "GPT analysis summarizes the current data snapshot. It does not replace independent research or personal risk controls.": "GPT 分析会总结当前数据快照，但不能代替独立研究和个人风险控制。",
            "Generate order draft": "生成订单草稿",
            "I confirm this draft": "我确认该订单草稿",
            "Index / ETF proxies": "指数 / ETF 参考标的",
            "Indicator Snapshot": "指标快照",
            "K-Line + MACD View": "K 线与 MACD 图",
            "Latest Model Predictions": "最新模型预测",
            "Limit price": "限价",
            "Linked Accounts": "已连接账户",
            "Live paper P&L since latest Build click": "最近一次构建后的实时模拟盈亏",
            "Manual Trade Draft": "用户模拟订单草稿",
            "Market + K Line": "行情与 K 线",
            "Market Data": "市场数据",
            "Max order value": "单笔订单金额上限",
            "Max quantity": "最大数量",
            "Min move to count direction": "判定方向的最小涨跌幅",
            "Model Confidence": "模型置信度",
            "Model probability alert": "模型概率预警",
            "Models": "模型",
            "News NLP": "新闻 NLP",
            "Open + Closed Simulated Trades": "开放与已平仓模拟交易",
            "Order Log": "订单日志",
            "Paper mode": "模拟模式",
            "Performance Summary": "表现摘要",
            "Plain-English Technical Read": "技术指标通俗解读",
            "Portfolio Risk": "组合风险",
            "Positions": "持仓",
            "Prediction Memory": "预测记录",
            "Prediction horizon bars": "预测周期 K 线数",
            "Price above": "价格高于",
            "Price below": "价格低于",
            "Proceed carefully. Every live order still requires draft review and explicit confirmation.": "请谨慎操作。每笔真实订单仍需审核草稿并明确确认。",
            "Provider Status": "数据源状态",
            "Read-Only Account View": "只读账户视图",
            "Readable technical signal modules computed in Python from market data, independent from TradingView widgets.": "技术信号由 Python 根据市场数据计算，不依赖 TradingView 组件。",
            "Recent Orders": "最近订单",
            "Recent order days": "最近订单天数",
            "Refresh account data": "刷新账户数据",
            "Risk Checks": "风险检查",
            "Run AI simulation step": "运行 AI 模拟步骤",
            "Run evolution cycle": "运行进化周期",
            "Run watchlist paper cycle": "运行自选股模拟周期",
            "Schwab Payload Preview": "Schwab 数据预览",
            "Self-Evolving Model Pool": "自进化模型池",
            "Short Trust Read": "简要可信度解读",
            "Sim quantity per strategy": "每个策略的模拟数量",
            "Start here: refresh intelligence, review market/news context, then choose whether to inspect AI paper recommendations.": "从这里开始：刷新市场信息，查看行情和新闻背景，再决定是否查看 AI 模拟交易建议。",
            "Stop loss": "止损",
            "Strategy Replay": "策略回放",
            "Submit confirmed draft": "提交已确认草稿",
            "Symbol validation clean": "股票代码验证通过",
            "Take profit": "止盈",
            "Technical Indicators": "技术指标",
            "The AI scans the selected universe plus any symbols you add. The broad universe is a local liquid tradable sample for development; production all-stock scanning will use a live symbol master and scheduled batch scans.": "AI 会扫描所选市场范围和你额外添加的股票。开发环境使用本地高流动性可交易样本；正式部署将使用实时股票目录和定时分批扫描。",
            "This execution feature is still under development. Schwab account access is read-only here; AI recommendations remain paper/simulation outputs unless live trading is explicitly enabled and the user confirms an order.": "真实下单功能仍在开发中。当前 Schwab 账户仅供只读访问；除非明确启用真实交易且用户确认订单，AI 建议仍只用于模拟。",
            "Track whether AI portfolio signals are proving themselves through paper P&L, model prediction memory, and portfolio validation.": "通过模拟盈亏、模型预测记录和组合验证，跟踪 AI 组合信号是否经得起验证。",
            "TradingView / Index Inputs": "TradingView / 指数输入",
            "TradingView symbol": "TradingView 标的",
            "Chart symbol": "图表股票",
            "Validation KPIs": "验证关键指标",
            "Validation history": "验证历史",
            "Validation improves as the app records more paper trades and resolved predictions. Early results should be treated as learning-stage evidence.": "随着系统记录更多模拟交易和已验证预测，验证结果会逐步可靠。早期数据只能视为学习阶段的参考。",
            "Volatility alert": "波动率预警",
            "Schwab username, password, and 2FA must only be entered on Schwab's official OAuth page.": "Schwab 用户名、密码和两步验证信息只能在 Schwab 官方 OAuth 页面输入。",
            "This app is paper-first. Live trading remains locked unless explicitly enabled and tested.": "本应用以模拟交易为主。除非明确启用并完成测试，真实交易将始终保持锁定。",
            "AI agents produce signals and drafts; the user must confirm before any live order is submitted.": "AI 智能体只生成信号和订单草稿；任何真实订单提交前都必须由用户确认。",
            "Warning: This app is for research and education only. AI output is not financial advice, may be wrong, and creates no liability for trading losses. Live orders require user review and confirmation.": "风险提示：本应用仅用于研究和教育。AI 输出不构成投资建议，可能存在错误，不对交易损失承担责任。真实订单必须由用户审核并确认。"
          }
        };
        const placeholderTranslations = {
          "Type ticker or company name": "搜索股票代码或公司",
          "Type ticker/company, then press Enter": "搜索股票代码或公司，输入后按回车",
          "Type ticker": "输入股票代码",
          "Type ticker or company": "搜索股票代码或公司",
          "Search ticker/company or type any ticker": "搜索股票代码或公司，也可直接输入代码"
        };
        function translateStaticText(lang) {
          const zh = appTranslations.zh;
          const nodes = document.querySelectorAll('h1,h2,h3,h4,h5,p,label,button,a,li,.nav-link,.navbar-brand,.label,.big-symbol,.control-section-title,.short-toggle-label');
          nodes.forEach(function(node) {
            // Never replace a container's textContent: doing so removes its links,
            // inputs, icons, and the Bootstrap/Shiny navigation behavior attached to them.
            if (node.children && node.children.length > 0) return;
            const current = (node.textContent || '').trim();
            if (!node.dataset.enText && zh[current]) node.dataset.enText = current;
            const en = node.dataset.enText;
            if (en) node.textContent = lang === 'zh' && zh[en] ? zh[en] : en;
          });
          document.querySelectorAll('input[placeholder],textarea[placeholder]').forEach(function(node) {
            const current = node.getAttribute('placeholder') || '';
            if (!node.dataset.enPlaceholder && placeholderTranslations[current]) node.dataset.enPlaceholder = current;
            const en = node.dataset.enPlaceholder;
            if (en) node.setAttribute('placeholder', lang === 'zh' ? placeholderTranslations[en] : en);
          });
        }
        document.addEventListener('change', function(event) {
          if (event.target && event.target.id === 'language') {
            const lang = event.target.value;
            translateStaticText(lang);
            for (const id of ['site_account_link', 'site_create_account']) {
              const link = document.getElementById(id);
              if (link) {
                const url = new URL(link.href);
                url.searchParams.set('lang', lang);
                link.href = url.pathname + url.search;
              }
            }
          }
        });
        const primarySymbolStorageKey = 'schwabRiskAdvisor.primarySymbol';
        function cleanPrimarySymbol(value) {
          return String(value || '')
            .trim()
            .replace(/^[A-Za-z]+:/, '')
            .replace(/^[,$]+/, '')
            .split(' - ')[0]
            .replace(/[^A-Za-z0-9.-]/g, '')
            .replace(/-/g, '.')
            .toUpperCase();
        }
        function persistPrimarySymbol(value) {
          const symbol = cleanPrimarySymbol(value);
          if (!symbol) return;
          try {
            localStorage.setItem(primarySymbolStorageKey, symbol);
            const url = new URL(window.location.href);
            url.searchParams.set('symbol', symbol);
            history.replaceState(null, '', url.pathname + url.search + url.hash);
          } catch (error) {
            // Ignore storage/history failures; Shiny still receives the selected value.
          }
        }
        function restorePrimarySymbol() {
          let symbol = '';
          try {
            const url = new URL(window.location.href);
            symbol = cleanPrimarySymbol(url.searchParams.get('symbol')) || cleanPrimarySymbol(localStorage.getItem(primarySymbolStorageKey));
          } catch (error) {
            symbol = '';
          }
          if (symbol && window.Shiny) {
            Shiny.setInputValue('restore_primary_symbol', symbol, {priority: 'event'});
          }
        }
        document.addEventListener('change', function(event) {
          const target = event.target;
          if (target && (target.id === 'symbol' || target.id === 'chart_symbol')) persistPrimarySymbol(target.value);
        });
        document.addEventListener('shiny:inputchanged', function(event) {
          if (event.name === 'symbol' || event.name === 'chart_symbol') persistPrimarySymbol(event.value);
        });
        document.addEventListener('shiny:value', function() {
          const picker = document.getElementById('language');
          if (picker) setTimeout(function(){ translateStaticText(picker.value); }, 0);
        });
        document.addEventListener('shiny:connected', restorePrimarySymbol);
        document.addEventListener('DOMContentLoaded', function() {
          const picker = document.getElementById('language');
          if (picker) translateStaticText(picker.value);
          setTimeout(restorePrimarySymbol, 250);
        });
        """
    ),
    ui.div(
        ui.div(
            ui.h2("AI Market Advisor"),
            ui.p(
                "Multi-symbol market intelligence, AI simulated portfolios, Schwab read-only account connectivity, and locked user-confirmed execution controls.",
                class_="app-subtitle",
            ),
        ),
        ui.div(
            ui.input_select("language", "Language", choices={"en": "English", "zh": "中文"}, selected=lang),
            ui.tags.a(
                "My account" if signed_in else "Email sign in",
                href=("/account" if signed_in else "/account/login") + f"?lang={lang}",
                id="site_account_link",
            ),
            ui.tags.a("Create account", href=f"/account/register?lang={lang}", id="site_create_account", class_="ms-2") if not signed_in else None,
            class_="language-picker",
        ),
        class_="top-shell",
    ),
    ui.output_ui("metrics"),
    ui.navset_bar(
        ui.nav_panel(
            "Home",
            ui.p("Start here: refresh intelligence, review market/news context, then choose whether to inspect AI paper recommendations.", class_="section-note"),
            ui.h4("Famous Stocks"),
            ui.output_ui("popular_price_strip"),
            ui.card(
                ui.h4("Market Control"),
                ui.div(
                    ui.div(
                        ui.input_selectize(
                            "symbol",
                            "Primary symbol",
                            choices=SYMBOL_SEARCH_CHOICES,
                            selected="TSLA",
                            options={
                                "placeholder": "Type ticker or company name",
                                "create": True,
                                "persist": False,
                                "maxOptions": 80,
                            },
                        )
                    ),
                    ui.div(
                        ui.input_select(
                            "market_universe",
                            "Market universe",
                            choices=MARKET_UNIVERSE_CHOICES,
                            selected="all_us",
                        )
                    ),
                    ui.div(
                        ui.input_selectize(
                            "custom_symbols",
                            "Add symbols",
                            choices=SYMBOL_SEARCH_CHOICES,
                            selected=[],
                            multiple=True,
                            remove_button=True,
                            options={
                                "placeholder": "Type ticker/company, then press Enter",
                                "create": True,
                                "persist": False,
                                "maxItems": 100,
                                "maxOptions": 300,
                            },
                        )
                    ),
                    ui.div(ui.input_slider("days", "History days", min=180, max=900, value=420, step=30)),
                    ui.div(ui.input_select("interval", "K-line interval", choices=["hour", "minute", "daily"], selected="hour")),
                    ui.div(ui.input_slider("news_limit", "News", min=3, max=20, value=10)),
                    ui.div(ui.input_action_button("refresh", "Refresh data", class_="btn-primary"), ui.input_action_button("refresh_home_intelligence", "Run AI scan", class_="btn-primary"), class_="control-actions"),
                    class_="control-grid",
                ),
                ui.p("The background scanner screens the complete listed market first, then applies news, K-lines, technical indicators, ML, and evolution models to dynamic candidates. Added symbols receive priority without narrowing the market.", class_="control-help"),
                ui.output_ui("symbol_guard_status"),
            ),
            ui.div(
                ui.div(
                    ui.div(
                        ui.card(
                            ui.div(
                                ui.div(ui.div("Market Summary", class_="big-symbol"), ui.output_ui("home_market_header")),
                                ui.div(
                                    ui.input_selectize(
                                        "chart_symbol",
                                        "Chart symbol",
                                        choices=SYMBOL_SEARCH_CHOICES,
                                        selected="TSLA",
                                        options={
                                            "placeholder": "Type ticker or company name",
                                            "create": True,
                                            "persist": False,
                                            "maxOptions": 80,
                                        },
                                    ),
                                    ui.input_action_button("refresh_chart", "Refresh chart", class_="btn-primary"),
                                    class_="control-actions",
                                ),
                                class_="market-title",
                            ),
                            ui.output_ui("home_market_summary_chart"),
                        ),
                        ui.div(
                            ui.card(ui.h4("Major Watchlist"), ui.output_ui("home_watchlist_rail")),
                            ui.card(ui.h4("Notable Data"), ui.output_ui("home_notable_data_table")),
                            class_="right-rail",
                        ),
                        class_="market-summary-grid",
                    ),
                ),
                ui.card(
                    ui.h4("Hot News"),
                    ui.output_ui("home_hot_news_table"),
                    ui.output_ui("home_news_center_link"),
                    class_="news-rail",
                ),
                class_="home-grid",
            ),
            ui.div(ui.h4("AI Market Pulse"), ui.output_ui("home_market_pulse"), class_="home-pulse-band"),
            ui.div(
                ui.div(
                    ui.div(ui.h4("AI Paper Trade Ideas"), ui.p("Customer-specific plan learned from news, K-lines, evolved models, and six AI portfolio strategies. Simulation only.", class_="section-note")),
                    ui.div(
                        ui.tags.button(
                            "Generate ideas",
                            id="generate_home_trade_ideas_button",
                            type="button",
                            class_="btn btn-primary",
                            onclick=(
                                "if (document.activeElement) document.activeElement.blur();"
                                "const button=this; button.disabled=true;"
                                "setTimeout(function(){"
                                "if(window.Shiny){Shiny.setInputValue('generate_home_trade_ideas', Date.now(), {priority:'event'});}"
                                "button.disabled=false;"
                                "}, 350);"
                            ),
                        ),
                        ui.output_ui("home_apply_paper_plan_button"),
                        class_="idea-actions",
                    ),
                    class_="idea-toolbar",
                ),
                ui.div(
                    ui.input_numeric("client_budget", "Total portfolio budget", value=100000, min=1000, step=1000),
                    ui.input_select(
                        "client_risk_profile",
                        "Risk preference",
                        choices={"LOW": "Low", "MEDIUM": "Medium", "HIGH": "High"},
                        selected="MEDIUM",
                    ),
                    ui.input_text_area(
                        "client_holdings",
                        "Current holdings (blank means zero)",
                        value="",
                        placeholder="AAPL:10, TSLA:-3",
                        rows=2,
                    ),
                    class_="client-plan-controls",
                ),
                ui.output_ui("home_recommendation_summary"),
                ui.output_ui("home_apply_paper_plan_status"),
                ui.output_ui("home_trade_idea_cards"),
                class_="home-ideas-section",
            ),
            ui.p(
                "Warning: This app is for research and education only. AI output is not financial advice, may be wrong, and creates no liability for trading losses. Live orders require user review and confirmation.",
                class_="small muted",
            ),
        ),
        ui.nav_panel(
            "AI Simulated Portfolios",
            ui.p("Build multi-symbol paper portfolios from the watchlist. These simulations do not touch the linked Schwab account.", class_="section-note"),
            ui.navset_tab(
                ui.nav_panel(
                    "Build & Live",
                    ui.div(
                        ui.card(
                            ui.h4("AI Portfolio Builder"),
                            ui.p("Portfolio uses broad-market index context and the full cached US stock universe automatically.", class_="section-note"),
                            ui.output_ui("portfolio_index_context"),
                            ui.div(
                                ui.input_numeric("portfolio_capital", "Sim capital", value=100000, min=1000, step=1000),
                                ui.input_select(
                                    "portfolio_margin_type",
                                    "Margin profile",
                                    choices=MARGIN_PROFILE_CHOICES,
                                    selected="REG_T",
                                ),
                                ui.input_numeric("portfolio_max_leverage", "Maximum leverage", value=2.0, min=1.0, max=4.0, step=0.1),
                                ui.input_numeric("portfolio_max_positions", "Max positions per AI portfolio", value=12, min=1, max=100, step=1),
                                ui.input_slider("portfolio_max_weight", "Max position weight", min=0.02, max=0.30, value=0.12, step=0.01),
                                ui.input_slider("portfolio_gross_limit", "Target gross exposure", min=0.10, max=3.00, value=1.00, step=0.05),
                                ui.input_slider("portfolio_min_score", "Min opportunity score", min=0.30, max=0.90, value=0.58, step=0.01),
                                ui.div(ui.input_checkbox("portfolio_allow_short", "", value=True), ui.span("Allow shorts", class_="short-toggle-label"), class_="short-toggle"),
                                class_="portfolio-controls builder-control-grid",
                            ),
                            ui.output_ui("portfolio_universe_status"),
                            ui.div(
                                ui.input_action_button("build_ai_portfolio", "Full AI build & start simulation", class_="btn-primary") if admin else None,
                                class_="portfolio-action-row",
                            ),
                        ),
                        ui.card(
                            ui.h4("Simulation Status"),
                            ui.output_ui("market_session_status_card"),
                            ui.output_ui("portfolio_permission_status"),
                            ui.output_ui("portfolio_manager_status"),
                            ui.output_ui("ai_margin_status"),
                            ui.output_ui("portfolio_quote_status"),
                        ),
                        class_="portfolio-hero",
                    ),
                    ui.h4("AI Portfolio Performance"),
                    ui.output_ui("simulated_portfolio_cards"),
                    ui.card(
                        ui.h4("Portfolio P&L Since Build"),
                        ui.output_ui("ai_portfolio_pnl_chart"),
                        ui.p("Tracks each AI strategy portfolio from the latest Full AI build click. It is mark-to-market paper P&L, not final realized performance.", class_="control-help"),
                    ),
                ),
                ui.nav_panel(
                    "Holdings & Ideas",
                    ui.layout_columns(
                        ui.card(ui.h4("Current AI Order Ideas"), ui.output_ui("portfolio_plan_cards")),
                        ui.card(ui.h4("Current AI Paper Holdings"), ui.output_ui("ai_portfolio_holding_cards")),
                        col_widths=[7, 5],
                    ),
                ),
                ui.nav_panel(
                    "Validation",
                    ui.p("Track whether AI portfolio signals are proving themselves through paper P&L, model prediction memory, and portfolio validation.", class_="section-note"),
                    ui.layout_columns(
                        ui.card(ui.h4("Validation KPIs"), ui.output_ui("validation_kpi_table")),
                        ui.card(ui.h4("Cumulative Paper P&L"), ui.output_ui("validation_equity_chart")),
                        col_widths=[5, 7],
                    ),
                    ui.card(ui.h4("Short Trust Read"), ui.output_ui("validation_short_read")),
                    ui.layout_columns(
                        ui.card(ui.h4("AI Agent Validation"), ui.output_ui("paper_agent_validation_table")),
                        ui.card(ui.h4("Evolution Model Validation"), ui.output_ui("evolution_validation_table")),
                        col_widths=[6, 6],
                    ),
                    ui.card(ui.h4("AI Portfolio Validation"), ui.output_ui("portfolio_validation_table")),
                    ui.p(
                        "Validation improves as the app records more paper trades and resolved predictions. Early results should be treated as learning-stage evidence.",
                        class_="small muted",
                    ),
                ),
                id="portfolio_subpage",
                selected="Build & Live",
            ),
        ),
        ui.nav_panel(
            "Manual Paper Trading",
            *([
            ui.p("Practice realistic long/short paper orders with local simulated capital. No broker order is sent.", class_="section-note"),
            ui.div(
                ui.card(
                    ui.h4("Manual Order Ticket"),
                    ui.div(
                        ui.input_selectize(
                            "manual_symbol",
                            "Symbol",
                            choices=SYMBOL_SEARCH_CHOICES,
                            selected="TSLA",
                            options={"placeholder": "Type ticker", "create": True, "persist": False, "maxOptions": 80},
                        ),
                        ui.input_select(
                            "manual_action",
                            "Action",
                            choices={
                                "BUY_TO_OPEN": "Buy to open long",
                                "SELL_TO_CLOSE": "Sell to close long",
                                "SELL_SHORT": "Sell short to open",
                                "BUY_TO_COVER": "Buy to cover short",
                            },
                            selected="BUY_TO_OPEN",
                        ),
                        ui.input_numeric("manual_qty", "Quantity", value=1, min=1, max=100000, step=1),
                        ui.input_numeric("manual_starting_equity", "Starting equity", value=100000, min=1000, step=1000),
                        ui.input_select(
                            "manual_margin_type",
                            "Margin profile",
                            choices={
                                "CASH": "Cash account (1x)",
                                "REG_T": "Reg T margin (up to 2x)",
                                "PORTFOLIO_MARGIN": "Portfolio margin research (up to 4x)",
                            },
                            selected="REG_T",
                        ),
                        ui.input_numeric("manual_max_leverage", "Maximum leverage", value=2.0, min=1.0, max=4.0, step=0.1),
                        ui.input_select(
                            "manual_borrow_class",
                            "Short locate / borrow",
                            choices={
                                "AUTO": "Auto estimate",
                                "EASY": "Easy to borrow",
                                "HARD": "Hard to borrow",
                                "UNAVAILABLE": "Unavailable",
                            },
                            selected="AUTO",
                        ),
                        ui.input_select("manual_order_type", "Order type", choices=["MARKET", "LIMIT"], selected="MARKET"),
                        ui.input_numeric("manual_limit_price", "Limit / execution price", value=0, min=0, step=0.01),
                        ui.input_action_button("manual_submit_order", "Submit paper order", class_="btn-primary"),
                        class_="portfolio-controls",
                    ),
                    ui.p("Market orders use the latest available price. Limit orders use the entered price as the simulated execution price.", class_="control-help"),
                ),
                ui.card(
                    ui.h4("Manual Paper Account"),
                    ui.output_ui("manual_trade_status"),
                    ui.output_ui("manual_summary_cards"),
                    ui.output_ui("manual_margin_status"),
                    ui.input_action_button("manual_reset_account", "Reset paper account", class_="btn-secondary"),
                ),
                class_="portfolio-hero",
            ),
            ui.layout_columns(
                ui.card(ui.h4("Open Manual Positions"), ui.output_ui("manual_open_position_cards")),
                ui.card(ui.h4("Manual Trade History"), ui.output_ui("manual_trade_history_table")),
                col_widths=[6, 6],
            ),
            ] if signed_in else [ui.output_ui("paper_account_sign_in")]),
        ),
        ui.nav_panel(
            "Technical Signals",
            ui.p("Readable technical signal modules computed in Python from market data, independent from TradingView widgets.", class_="section-note"),
            ui.card(ui.h4("Plain-English Technical Read"), ui.output_ui("technical_plain_read")),
            ui.layout_columns(
                ui.card(ui.h4("Indicator Snapshot"), ui.output_ui("technical_indicator_table")),
                ui.card(ui.h4("Bias Score"), ui.output_ui("technical_score_table")),
                col_widths=[7, 5],
            ),
            ui.card(ui.h4("K-Line + MACD View"), output_widget("price_chart")),
        ),
        ui.nav_panel(
            "Watchlist Monitor",
            ui.p("Scan all watchlist symbols with news, K-line, technical indicators, and evolved AI model votes.", class_="section-note"),
            ui.input_action_button("scan_watchlist_agents", "Scan watchlist", class_="btn-primary"),
            ui.output_text("watchlist_agents_status"),
            ui.h4("AI Signal Monitor"),
            ui.output_ui("watchlist_agents_table"),
            ui.h4("News Monitor"),
            ui.output_ui("watchlist_news_table"),
        ),
        ui.nav_panel(
            "News Center",
            ui.p("Full watchlist news stream with links and AI context. Headlines open in the original news source.", class_="section-note"),
            ui.output_ui("popular_price_strip_news"),
            ui.card(ui.h4("Live News Stream"), ui.output_ui("full_news_feed")),
        ),
        ui.nav_panel(
            "Alerts",
            ui.output_data_frame("alerts_indicator_table"),
            ui.hr(),
            ui.layout_columns(
                ui.input_numeric("price_above", "Price above", value=0, min=0, step=1),
                ui.input_numeric("price_below", "Price below", value=0, min=0, step=1),
                ui.input_slider("prob_alert", "Model probability alert", min=0.50, max=0.90, value=0.65, step=0.01),
                ui.input_slider("vol_alert", "Volatility alert", min=0.15, max=1.00, value=0.45, step=0.01),
            ),
            ui.output_data_frame("alerts_table"),
        ),
        ui.nav_panel(
            "GPT Market Analysis",
            ui.layout_columns(
                ui.input_text("index_watchlist", "Index / ETF proxies", value="SPY, QQQ, DIA, IWM, VXX"),
                ui.input_action_button("run_gpt_market_analysis", "Analyze with GPT", class_="btn-primary"),
            ),
            ui.h4("TradingView / Index Inputs"),
            ui.output_data_frame("market_index_table"),
            ui.h4("GPT Client Analysis"),
            ui.output_text("gpt_market_analysis_text"),
            ui.p(
                "GPT analysis summarizes the current data snapshot. It does not replace independent research or personal risk controls.",
                class_="small muted",
            ),
        ),
        ui.nav_panel(
            "TradingView Charts",
            ui.input_text("tradingview_symbol", "TradingView symbol", value="NASDAQ:TSLA"),
            ui.output_ui("tradingview_full_widget"),
        ),
        *([ui.nav_panel(
            "Schwab Link",
            ui.output_ui("live_trading_lock_banner"),
            ui.h4("Connection Status"),
            ui.output_text("schwab_link_summary"),
            ui.output_data_frame("schwab_link_table"),
            ui.h4("Read-Only Account View"),
            ui.layout_columns(
                ui.input_numeric("account_order_days", "Recent order days", value=30, min=1, max=365, step=1),
                ui.input_action_button("refresh_schwab_account", "Refresh account data", class_="btn-primary"),
            ),
            ui.output_text("schwab_account_status"),
            ui.h5("Linked Accounts"),
            ui.output_data_frame("schwab_account_numbers_table"),
            ui.h5("Balances"),
            ui.output_data_frame("schwab_account_summary_table"),
            ui.h5("Positions"),
            ui.output_data_frame("schwab_positions_table"),
            ui.h5("Recent Orders"),
            ui.output_data_frame("schwab_orders_table"),
            ui.h4("Execution Boundary"),
            ui.tags.ul(
                ui.tags.li("Schwab username, password, and 2FA must only be entered on Schwab's official OAuth page."),
                ui.tags.li("This app is paper-first. Live trading remains locked unless explicitly enabled and tested."),
                ui.tags.li("AI agents produce signals and drafts; the user must confirm before any live order is submitted."),
            ),
            ui.hr(),
            ui.h4("Manual Trade Draft"),
            ui.layout_columns(
                ui.input_select("trade_action", "Action", choices=["BUY", "SELL"], selected="BUY"),
                ui.input_numeric("trade_qty", "Quantity", value=1, min=1, max=1000, step=1),
                ui.input_select("order_type", "Order type", choices=["MARKET", "LIMIT"], selected="LIMIT"),
                ui.input_numeric("limit_price", "Limit price", value=0, min=0, step=0.01),
            ),
            ui.layout_columns(
                ui.input_numeric("max_order_value", "Max order value", value=500, min=1, step=50),
                ui.input_numeric("max_quantity", "Max quantity", value=10, min=1, step=1),
                ui.input_checkbox("allow_paper_mode", "Paper mode", value=True),
                ui.input_checkbox("confirm_trade", "I confirm this draft", value=False),
            ),
            ui.input_action_button("generate_order", "Generate order draft", class_="btn-primary"),
            ui.input_action_button("submit_order", "Submit confirmed draft", class_="btn-danger"),
            ui.br(),
            ui.output_ui("order_draft_view"),
            ui.output_text("order_submit_status"),
            ui.h4("Order Log"),
            ui.output_data_frame("order_log_table"),
        ),
        ui.nav_panel(
            "Admin / Developer",
            ui.navset_tab(
                ui.nav_panel(
                    "Market Scanner",
                    ui.card(
                        ui.h4("Market Scanner Settings"),
                        ui.div(
                            ui.input_select(
                                "portfolio_market_universe",
                                "AI scan universe",
                                choices=MARKET_UNIVERSE_CHOICES,
                                selected="all_us",
                            ),
                            ui.input_selectize(
                                "portfolio_custom_symbols",
                                "Add/hedge symbols",
                                choices=SYMBOL_SEARCH_CHOICES,
                                selected=[],
                                multiple=True,
                                remove_button=True,
                                options={
                                    "placeholder": "Search ticker/company or type any ticker",
                                    "create": True,
                                    "persist": False,
                                    "maxItems": 100,
                                    "maxOptions": 300,
                                },
                            ),
                            class_="portfolio-controls",
                        ),
                        ui.div(
                            ui.span("Market scanner", class_="control-section-title"),
                            ui.input_action_button("run_market_scan_batch", "Scan next batch now", class_="btn-secondary"),
                            class_="scanner-section-head",
                        ),
                        ui.div(
                            ui.div(ui.input_checkbox("background_scan_enabled", "", value=True), ui.span("Background all-market scan", class_="short-toggle-label"), class_="short-toggle"),
                            ui.input_numeric("background_scan_batch_size", "Symbols per batch", value=12, min=2, max=100, step=1),
                            ui.input_numeric("background_scan_interval", "Batch interval (seconds)", value=60, min=20, max=1800, step=10),
                            ui.input_numeric("scan_cache_hours", "Cache freshness (hours)", value=48, min=1, max=168, step=1),
                            class_="scanner-control-grid",
                        ),
                        ui.output_ui("background_scan_status"),
                    ),
                ),
                ui.nav_panel("Market + K Line", output_widget("price_chart_admin"), ui.output_text("data_source")),
                ui.nav_panel("News NLP", ui.output_text("keyword_summary"), ui.output_data_frame("news_table")),
                ui.nav_panel(
                    "AI Evolution",
                    ui.layout_columns(
                        ui.input_numeric("evolution_horizon", "Prediction horizon bars", value=5, min=1, max=50, step=1),
                        ui.input_slider("evolution_min_move", "Min move to count direction", min=0.0005, max=0.02, value=0.002, step=0.0005),
                        ui.input_numeric("evolution_bootstrap", "Bootstrap bars", value=220, min=80, max=900, step=20),
                        ui.input_action_button("run_evolution", "Run evolution cycle", class_="btn-primary"),
                    ),
                    ui.output_text("evolution_status"),
                    ui.h4("Evolved Ensemble Decision"),
                    ui.output_data_frame("evolution_decision_table"),
                    ui.h4("Self-Evolving Model Pool"),
                    ui.output_data_frame("evolution_registry_table"),
                    ui.h4("Latest Model Predictions"),
                    ui.output_data_frame("evolution_current_prediction_table"),
                    ui.h4("Prediction Memory"),
                    ui.output_data_frame("evolution_memory_table"),
                ),
                ui.nav_panel(
                    "AI Paper Trading",
                    ui.layout_columns(
                        ui.input_numeric("paper_qty", "Sim quantity per strategy", value=1, min=1, max=1000, step=1),
                        ui.input_slider("take_profit", "Take profit", min=0.005, max=0.20, value=0.03, step=0.005),
                        ui.input_slider("stop_loss", "Stop loss", min=0.005, max=0.20, value=0.02, step=0.005),
                        ui.input_action_button("run_ai_paper", "Run AI simulation step", class_="btn-primary"),
                        ui.input_action_button("run_watchlist_paper", "Run watchlist paper cycle"),
                    ),
                    ui.output_text("paper_status"),
                    ui.h4("AI Agent Signals"),
                    ui.output_data_frame("strategy_signal_table"),
                    ui.h4("Agent Trust Scores"),
                    ui.output_data_frame("agent_trust_table"),
                    ui.h4("Performance Summary"),
                    ui.output_data_frame("paper_summary_table"),
                    ui.h4("Open + Closed Simulated Trades"),
                    ui.output_data_frame("paper_trade_table"),
                ),
                ui.nav_panel("Models", ui.output_data_frame("model_table"), ui.output_data_frame("ensemble_table")),
                ui.nav_panel("Technical Indicators", ui.output_data_frame("technical_indicator_table_admin"), ui.output_data_frame("technical_score_table_admin")),
                ui.nav_panel("Backtest", output_widget("backtest_chart"), ui.output_text("model_note")),
                ui.nav_panel("Strategy Replay", ui.output_text("replay_note"), ui.output_data_frame("strategy_replay_table")),
                ui.nav_panel("Model Confidence", ui.output_data_frame("confidence_breakdown_table")),
                ui.nav_panel("Data Health", ui.output_data_frame("data_health_table")),
                ui.nav_panel("Event Risk", ui.output_data_frame("event_risk_table")),
                ui.nav_panel("Portfolio Risk", ui.output_data_frame("portfolio_risk_table")),
                ui.nav_panel("Provider Status", ui.h4("Market Data"), ui.output_data_frame("market_status"), ui.h4("News"), ui.output_data_frame("news_status")),
                ui.nav_panel("AI Opportunity Debug", ui.output_data_frame("portfolio_opportunity_table"), ui.output_data_frame("ai_portfolio_summary_table")),
            ),
        )] if admin else []),
        title="AI Market",
        id="main_nav",
        selected="Home",
        navbar_options=ui.navbar_options(bg="#0f172a", theme="dark", underline=True),
    ),
    )


def server(input: Inputs, output: Outputs, session: Session):
    token = session_token(session.http_conn)
    account = SITE_ACCOUNTS.current(token)

    def current_account():
        return SITE_ACCOUNTS.current(token) if account else None

    def is_admin() -> bool:
        active = current_account()
        return bool(active and active.is_admin)

    def optional_input(name: str, default):
        try:
            value = input[name]()
        except SilentException:
            return default
        return default if value is None else value

    def manual_storage():
        return paper_storage(None if account.is_admin else Path("data/users") / account.id)

    def read_owned_manual_trades():
        if not current_account():
            return empty_manual_trades()
        with manual_storage():
            return read_manual_trades()

    def update_manual_position_tracker(trades, reset_history=False):
        REALTIME_PNL_TRACKER.replace_manual_positions(
            trades, reset_history=reset_history, owner_id=None if account.is_admin else account.id,
        )

    @reactive.Effect
    async def _check_account_session():
        if account:
            reactive.invalidate_later(15)
            if not current_account():
                await session.close()

    @render.ui
    def paper_account_sign_in():
        zh = input.language() == "zh"
        lang = "zh" if zh else "en"
        return ui.div(
            ui.tags.a("邮箱登录" if zh else "Email sign in", href=f"/account/login?lang={lang}", class_="btn btn-primary"),
            ui.tags.a("创建账户" if zh else "Create account", href=f"/account/register?lang={lang}", class_="btn btn-secondary ms-2"),
            class_="empty-state",
        )

    refresh_tick = reactive.Value(0)
    selected_market_event_tick = reactive.Value(0)
    initial_data_requested = {"value": False}
    realtime_client_id = f"shiny:{uuid4()}"
    selected_market_event_marker = {"value": None}

    def _cleanup_realtime_session() -> None:
        MARKET_DATA_HUB.unsubscribe(realtime_client_id)
        MARKET_DATA_HUB.unsubscribe(f"{realtime_client_id}:valuation")

    session.on_ended(_cleanup_realtime_session)

    def on_main_nav(*names: str) -> bool:
        active = str(input.main_nav() or "Home")
        if active not in names:
            return False
        if active in {"Schwab Link", "Admin / Developer"}:
            return is_admin()
        if active == "Manual Paper Trading":
            return current_account() is not None
        return True

    def on_portfolio_subpage(*names: str) -> bool:
        return on_main_nav("AI Simulated Portfolios") and str(input.portfolio_subpage() or "Build & Live") in names

    column_labels_zh = {
        "Date": "日期",
        "timestamp": "时间",
        "created_at": "创建时间",
        "updated_at": "更新时间",
        "resolved_at": "验证时间",
        "message": "说明",
        "metric": "指标",
        "value": "数值",
        "note": "说明",
        "symbol": "股票代码",
        "title": "新闻标题",
        "source": "来源",
        "provider": "数据源",
        "published": "发布时间",
        "status": "状态",
        "model": "模型",
        "strategy": "策略",
        "portfolio": "组合",
        "profile": "组合类型",
        "side": "方向",
        "direction": "方向",
        "action": "操作",
        "quantity": "数量",
        "weight": "权重",
        "score": "分数",
        "confidence": "置信度",
        "probability": "概率",
        "accuracy": "准确率",
        "precision": "精确率",
        "prediction": "预测",
        "actual": "实际结果",
        "reason": "原因",
        "rationale": "判断依据",
        "risk": "风险",
        "risk_label": "风险等级",
        "alert_level": "预警等级",
        "indicator": "技术指标",
        "interpretation": "解读",
        "component": "组成项",
        "bias": "偏向",
        "entry_price": "建仓价",
        "current_price": "当前价",
        "last_price": "最新价",
        "limit_price": "限价",
        "unrealized_pnl": "未实现盈亏",
        "realized_pnl": "已实现盈亏",
        "total_pnl": "总盈亏",
        "win_rate": "胜率",
        "max_drawdown": "最大回撤",
        "gross_notional": "总名义敞口",
        "market_value": "市值",
        "buying_power": "购买力",
        "cash": "现金",
        "account": "账户",
        "account_number": "账户编号",
        "order_id": "订单编号",
        "order_type": "订单类型",
        "duration": "有效期",
        "recent_return_pct": "近期收益率（%）",
        "annualized_vol_pct": "年化波动率（%）",
        "market_source": "行情来源",
        "last_candle": "最新 K 线时间",
        "area": "类别",
        "agent": "AI 策略",
        "model_name": "模型名称",
        "correct": "是否正确",
        "exit_price": "平仓价",
        "realized_return": "已实现收益率",
        "open_trades": "打开交易数",
        "closed_trades": "已平仓交易数",
        "avg_return": "平均收益率",
        "max_drawdown_like": "近似最大回撤",
        "validation_status": "验证状态",
        "resolved_predictions": "已验证预测数",
        "avg_realized_return": "平均已实现收益率",
        "signal": "信号",
        "detail": "详情",
        "event_type": "事件类型",
        "positions": "持仓数",
        "portfolio_weight": "组合权重",
        "concentration_flag": "集中度提示",
        "hash_value": "账户哈希值",
    }

    cell_labels_zh = {
        "OPEN": "持仓中",
        "CLOSED": "已平仓",
        "BLOCKED": "已拦截",
        "LONG": "做多",
        "SHORT": "做空",
        "BUY": "买入",
        "SELL": "卖出",
        "BUY_TO_OPEN": "买入建立多头",
        "SELL_TO_CLOSE": "卖出平掉多头",
        "SELL_SHORT": "卖空建立空头",
        "BUY_TO_COVER": "买入平掉空头",
        "MARKET": "市价单",
        "LIMIT": "限价单",
        "Bullish": "偏多",
        "Bearish": "偏空",
        "Bearish / Risk": "偏空 / 风险",
        "Neutral": "中性",
        "Oversold": "超卖",
        "Overbought": "超买",
        "Signal line reference": "信号线参考",
        "Momentum weakening": "动能减弱",
        "Fast trend": "快速趋势",
        "Slow trend": "慢速趋势",
        "Near upper band": "接近上轨",
        "Inside band": "位于布林带内",
        "Volatility band width": "波动区间宽度",
        "Range risk": "波动幅度风险",
        "Below VWAP": "低于 VWAP",
        "Above VWAP": "高于 VWAP",
        "Trending": "趋势明显",
        "Normal volume": "成交量正常",
        "Trend": "趋势",
        "Bollinger": "布林带",
        "High": "高",
        "Watch": "观察",
        "Normal": "正常",
        "Ready": "已就绪",
        "Pending": "等待中",
        "Available": "可用",
        "Unavailable": "不可用",
        "Connected": "已连接",
        "Disconnected": "未连接",
        "Exposure": "风险敞口",
        "Performance": "表现",
        "AI Agent": "AI 策略",
        "AI Portfolio": "AI 组合",
        "Open positions": "打开仓位",
        "Gross notional": "总名义敞口",
        "Total P&L": "总盈亏",
        "Closed win rate": "已平仓胜率",
        "Paper Trade P&L": "AI 策略模拟盈亏",
        "AI Portfolio P&L": "AI 组合盈亏",
        "Paper Win Rate": "模拟交易胜率",
        "Resolved Model Accuracy": "已验证模型准确率",
        "Open Paper Positions": "打开的策略模拟仓位",
        "Open Portfolio Positions": "打开的组合模拟仓位",
        "Total Trades": "交易总数",
        "Open Positions": "打开仓位",
        "Closed Trades": "已平仓交易",
        "Win Rate": "胜率",
        "Realized P&L": "已实现盈亏",
        "Unrealized P&L": "未实现盈亏",
        "learning": "积累样本中",
        "tracked": "持续跟踪中",
        "Ensemble": "集成模型",
        "Technical": "技术面",
        "Risk": "风险",
        "Model": "模型",
        "Strategy": "策略",
        "Up probability": "上涨概率",
        "MA gap": "均线差距",
        "Volatility": "波动率",
        "Market": "行情",
        "Interval": "K 线周期",
        "News": "新闻",
        "Trading": "交易",
        "active": "正常运行",
        "hour": "小时 K 线",
        "minute": "分钟 K 线",
        "daily": "日 K 线",
        "Earnings": "财报",
        "FOMC / Rates": "FOMC / 利率",
        "CPI / Inflation": "CPI / 通胀",
        "News Sentiment": "新闻情绪",
        "Regulatory / Legal": "监管 / 法律",
        "not connected": "未连接",
        "watchlist": "重点关注",
        "medium": "中等",
        "high": "高",
        "normal": "正常",
        "high for financials": "金融股风险较高",
        "keyword monitored": "关键词监控中",
    }

    empty_messages_zh = {
        "No current evolution predictions yet.": "暂无当前进化模型预测。",
        "No prediction memory yet.": "暂无预测记录。",
        "No AI opportunity ranking yet.": "暂无 AI 机会排名。",
        "No proposed AI portfolio yet.": "暂无 AI 组合方案。",
        "No AI portfolio paper trades yet.": "暂无 AI 组合模拟交易。",
        "No index data loaded yet.": "暂未加载指数数据。",
        "Not enough data to train models.": "数据不足，暂时无法训练模型。",
        "No ensemble output yet.": "暂无集成模型输出。",
        "No simulated AI trades yet.": "暂无 AI 模拟交易。",
        "No linked account data loaded yet.": "暂未加载已连接账户。",
        "No account summary loaded yet.": "暂未加载账户摘要。",
        "No positions loaded yet.": "暂未加载持仓。",
        "No recent orders loaded yet.": "暂未加载最近订单。",
        "No simulated portfolio exposure yet.": "暂无模拟组合敞口。",
        "No open simulated positions.": "当前没有开放的模拟持仓。",
    }

    def localize_cell_zh(value):
        if not isinstance(value, str):
            return value
        text = value.strip()
        if text in empty_messages_zh:
            return empty_messages_zh[text]
        if text in cell_labels_zh:
            return cell_labels_zh[text]
        translated = zh_agent(text)
        translated = zh_action(translated)
        translated = zh_reason(translated)
        translated = zh_risk_note(translated)
        translated = zh_profile(translated)
        translated = zh_portfolio_name(translated)
        return zh_dynamic_message(zh_market_source(translated))

    def localized_frame(frame: pd.DataFrame) -> pd.DataFrame:
        if input.language() != "zh" or not isinstance(frame, pd.DataFrame):
            return frame
        localized = frame.copy()
        for column in localized.select_dtypes(include=["object", "string"]).columns:
            if str(column).lower() not in {"title", "link", "url"}:
                localized[column] = localized[column].map(localize_cell_zh)
        return localized.rename(columns={column: column_labels_zh.get(str(column), str(column)) for column in localized.columns})

    raw_data_grid = render.DataGrid

    def localized_data_grid(frame: pd.DataFrame, **kwargs):
        return raw_data_grid(localized_frame(frame), **kwargs)

    current_draft = reactive.Value(None)
    order_message = reactive.Value("")
    order_log_tick = reactive.Value(0)
    paper_message = reactive.Value("")
    paper_tick = reactive.Value(0)
    manual_trade_message = reactive.Value("Manual paper account is ready.")
    manual_trade_tick = reactive.Value(0)
    watchlist_agents_frame = reactive.Value(pd.DataFrame())
    watchlist_agents_message = reactive.Value("Market universe scan is ready.")
    home_opportunities_frame = reactive.Value(pd.DataFrame())
    portfolio_opportunities_frame = reactive.Value(pd.DataFrame())
    portfolio_plan_frame = reactive.Value(pd.DataFrame())
    portfolio_prices = reactive.Value({})
    client_recommendation_frame = reactive.Value(pd.DataFrame())
    client_allocation_frame = reactive.Value(pd.DataFrame())
    strategy_learning_frame = reactive.Value(pd.DataFrame())
    client_recommendation_signature = reactive.Value("")
    client_recommendation_message = reactive.Value("Enter a budget and optional holdings, then generate ideas.")
    client_paper_plan_id = reactive.Value("")
    client_paper_plan_generated_at = reactive.Value(0.0)
    client_paper_plan_applied = reactive.Value(False)
    client_paper_plan_busy = reactive.Value(False)
    client_paper_plan_status = reactive.Value("")
    news_intelligence_message = reactive.Value("News intelligence is waiting for a market scan.")
    portfolio_trade_tick = reactive.Value(0)
    portfolio_click_count = reactive.Value(0)
    portfolio_build_busy = reactive.Value(False)
    portfolio_run_started = reactive.Value("")
    stored_portfolio_trades = user_visible_ai_trades(read_portfolio_trades())
    stored_open_positions = (
        not stored_portfolio_trades.empty
        and "status" in stored_portfolio_trades.columns
        and stored_portfolio_trades["status"].eq("OPEN").any()
    )
    portfolio_live_tracking_active = reactive.Value(bool(stored_open_positions))
    portfolio_manager_message = reactive.Value("AI portfolio manager is ready.")
    background_scan_tick = reactive.Value(0)
    background_scan_busy = reactive.Value(False)
    background_scan_initialized = {"value": False}
    background_scan_next_due = {"ts": time.monotonic() + 15.0}
    background_scan_process = {"process": None}
    background_scan_message = reactive.Value("Background market scanner is ready.")
    margin_tick = reactive.Value(0)
    margin_message = reactive.Value("Margin simulation is ready.")
    margin_cycle_initialized = {"value": False}
    initial_manual_trades = read_owned_manual_trades()
    manual_live_tracking_active = reactive.Value(False)
    portfolio_pnl_history: dict[str, list[tuple[float, float]]] = {}
    evolution_registry_frame = reactive.Value(read_registry())
    evolution_current_frame = reactive.Value(pd.DataFrame())
    evolution_decision_frame = reactive.Value(pd.DataFrame())
    evolution_message = reactive.Value("AI evolution engine is ready. Run a cycle to update model weights.")
    gpt_market_message = reactive.Value("Run GPT analysis after refreshing market intelligence.")
    schwab_account_message = reactive.Value("Schwab read-only account view is ready. Click refresh to load balances, positions, and recent orders.")
    schwab_account_numbers_frame = reactive.Value(pd.DataFrame())
    schwab_account_summary_value = reactive.Value(pd.DataFrame())
    schwab_positions_value = reactive.Value(pd.DataFrame())
    schwab_orders_value = reactive.Value(pd.DataFrame())

    REALTIME_PNL_TRACKER.replace_ai_positions(stored_portfolio_trades, reset_history=False)
    if account:
        update_manual_position_tracker(initial_manual_trades)

    @reactive.Effect
    @reactive.event(input.refresh)
    def _refresh():
        initial_data_requested["value"] = True
        fetch_stooq.cache_clear()
        fetch_news.cache_clear()
        clear_market_data_cache()
        clear_news_cache()
        clear_ai_result_cache()
        refresh_tick.set(refresh_tick.get() + 1)

    @reactive.Effect
    @reactive.event(input.open_news_center)
    def _open_news_center():
        ui.update_navs("main_nav", selected="News Center", session=session)

    @render.ui
    def home_news_center_link():
        label = "查看全部新闻" if input.language() == "zh" else "View all news"
        return ui.input_action_link("open_news_center", label, class_="rail-link")

    @reactive.Effect
    def _localize_shared_choices():
        zh = input.language() == "zh"
        universe_selected = str(input.market_universe() or "broad")
        interval_selected = str(input.interval() or "hour")
        trade_action_selected = str(input.trade_action() or "BUY")
        order_type_selected = str(input.order_type() or "LIMIT")
        client_risk_selected = str(input.client_risk_profile() or "MEDIUM")
        ui.update_select(
            "market_universe",
            choices=MARKET_UNIVERSE_CHOICES_ZH if zh else MARKET_UNIVERSE_CHOICES,
            selected=universe_selected,
        )
        ui.update_select(
            "interval",
            choices=(
                {"hour": "小时 K 线", "minute": "分钟 K 线", "daily": "日 K 线"}
                if zh
                else {"hour": "Hourly", "minute": "Minute", "daily": "Daily"}
            ),
            selected=interval_selected,
        )
        ui.update_selectize(
            "symbol",
            options={"placeholder": "搜索股票代码或公司" if zh else "Type ticker or company name"},
        )
        ui.update_selectize(
            "chart_symbol",
            options={"placeholder": "搜索股票代码或公司" if zh else "Type ticker or company name"},
        )
        ui.update_selectize(
            "custom_symbols",
            options={"placeholder": "搜索股票代码或公司，输入后按回车" if zh else "Type ticker/company, then press Enter"},
        )
        ui.update_select(
            "trade_action",
            choices={"BUY": "买入", "SELL": "卖出"} if zh else {"BUY": "Buy", "SELL": "Sell"},
            selected=trade_action_selected,
        )
        ui.update_select(
            "order_type",
            choices={"MARKET": "市价单", "LIMIT": "限价单"} if zh else {"MARKET": "Market", "LIMIT": "Limit"},
            selected=order_type_selected,
        )
        ui.update_select(
            "client_risk_profile",
            choices={"LOW": "低", "MEDIUM": "中", "HIGH": "高"} if zh else {"LOW": "Low", "MEDIUM": "Medium", "HIGH": "High"},
            selected=client_risk_selected,
        )

    @reactive.Effect
    @reactive.event(input.language)
    def _reset_language_specific_gpt_copy():
        gpt_market_message.set(
            "刷新市场信息后，可运行 GPT 市场分析。"
            if input.language() == "zh"
            else "Run GPT analysis after refreshing market intelligence."
        )

    @reactive.Effect
    def _localize_portfolio_builder_choices():
        zh = input.language() == "zh"
        universe_selected = str(optional_input("portfolio_market_universe", "all_us"))
        margin_selected = str(input.portfolio_margin_type() or "REG_T")
        manual_action_selected = str(optional_input("manual_action", "BUY_TO_OPEN"))
        manual_margin_selected = str(optional_input("manual_margin_type", "REG_T"))
        manual_borrow_selected = str(optional_input("manual_borrow_class", "AUTO"))
        manual_order_selected = str(optional_input("manual_order_type", "MARKET"))
        ui.update_select(
            "portfolio_market_universe",
            choices=MARKET_UNIVERSE_CHOICES_ZH if zh else MARKET_UNIVERSE_CHOICES,
            selected=universe_selected,
        )
        ui.update_select(
            "portfolio_margin_type",
            choices=MARGIN_PROFILE_CHOICES_ZH if zh else MARGIN_PROFILE_CHOICES,
            selected=margin_selected,
        )
        ui.update_selectize(
            "portfolio_custom_symbols",
            options={"placeholder": "搜索股票代码或公司，可直接输入代码" if zh else "Search ticker/company or type any ticker"},
        )
        ui.update_selectize(
            "manual_symbol",
            options={"placeholder": "搜索股票代码或公司" if zh else "Type ticker or company"},
        )
        ui.update_select(
            "manual_action",
            choices=(
                {
                    "BUY_TO_OPEN": "买入并建立多头",
                    "SELL_TO_CLOSE": "卖出并平掉多头",
                    "SELL_SHORT": "卖空并建立空头",
                    "BUY_TO_COVER": "买入并平掉空头",
                }
                if zh
                else {
                    "BUY_TO_OPEN": "Buy to open long",
                    "SELL_TO_CLOSE": "Sell to close long",
                    "SELL_SHORT": "Sell short to open",
                    "BUY_TO_COVER": "Buy to cover short",
                }
            ),
            selected=manual_action_selected,
        )
        ui.update_select(
            "manual_margin_type",
            choices=(
                {"CASH": "现金账户（1倍）", "REG_T": "Reg T 保证金（最高2倍）", "PORTFOLIO_MARGIN": "组合保证金模拟（最高4倍）"}
                if zh
                else {"CASH": "Cash account (1x)", "REG_T": "Reg T margin (up to 2x)", "PORTFOLIO_MARGIN": "Portfolio margin research (up to 4x)"}
            ),
            selected=manual_margin_selected,
        )
        ui.update_select(
            "manual_borrow_class",
            choices=(
                {"AUTO": "自动估算", "EASY": "容易借券", "HARD": "难借券", "UNAVAILABLE": "不可借券"}
                if zh
                else {"AUTO": "Auto estimate", "EASY": "Easy to borrow", "HARD": "Hard to borrow", "UNAVAILABLE": "Unavailable"}
            ),
            selected=manual_borrow_selected,
        )
        ui.update_select(
            "manual_order_type",
            choices={"MARKET": "市价模拟单", "LIMIT": "限价模拟单"} if zh else {"MARKET": "Market", "LIMIT": "Limit"},
            selected=manual_order_selected,
        )

    @reactive.Calc
    def symbol() -> str:
        return normalize_symbol(input.symbol())

    @reactive.Calc
    def chart_symbol() -> str:
        return normalize_symbol(input.chart_symbol() or input.symbol())

    @reactive.Effect
    @reactive.event(input.restore_primary_symbol)
    def _restore_primary_symbol():
        restored = normalize_symbol(input.restore_primary_symbol())
        if restored and restored != symbol():
            ui.update_selectize("symbol", selected=restored, session=session)
        if restored and restored != chart_symbol():
            ui.update_selectize("chart_symbol", selected=restored, session=session)

    @reactive.Effect
    @reactive.event(input.chart_symbol)
    def _sync_primary_symbol_from_chart_symbol():
        selected = chart_symbol()
        if selected and selected != symbol():
            ui.update_selectize("symbol", selected=selected, session=session)

    @reactive.Effect
    @reactive.event(input.symbol)
    def _sync_chart_symbol_from_primary_symbol():
        selected = symbol()
        if selected and selected != chart_symbol():
            ui.update_selectize("chart_symbol", selected=selected, session=session)

    @reactive.Effect
    def _sync_tradingview_symbol_to_primary():
        ui.update_text(
            "tradingview_symbol",
            value=tradingview_exchange_symbol(chart_symbol()),
            session=session,
        )

    @reactive.Calc
    def primary_symbol_error() -> str | None:
        _, error = resolve_symbol(input.symbol())
        return error

    @reactive.Calc
    def rejected_custom_symbols() -> list[str]:
        raw_items = []
        for input_id in ("custom_symbols", "portfolio_custom_symbols"):
            try:
                value = getattr(input, input_id)()
            except Exception:
                value = None
            if value:
                raw_items.extend(value if isinstance(value, (list, tuple, set)) else [value])
        if not raw_items:
            return []
        _, rejected = parse_symbol_list(raw_items, max_symbols=300)
        return rejected

    @reactive.Calc
    def watchlist_symbols() -> list[str]:
        universe_key = str(input.market_universe() or "broad")
        raw_custom = input.custom_symbols()
        return resolve_scan_symbols(universe_key, raw_custom)

    def portfolio_scan_symbols() -> list[str]:
        universe_key = str(optional_input("portfolio_market_universe", "all_us"))
        raw_custom = optional_input("portfolio_custom_symbols", [])
        return resolve_scan_symbols(universe_key, raw_custom)

    def portfolio_full_universe_symbols() -> list[str]:
        universe_key = str(optional_input("portfolio_market_universe", "all_us"))
        base_symbols = market_universe_symbols(universe_key)
        custom_symbols, _ = parse_symbol_list(optional_input("portfolio_custom_symbols", []), max_symbols=300)
        combined = custom_symbols if universe_key == "custom" else custom_symbols + list(base_symbols)
        return list(dict.fromkeys(normalize_symbol(ticker) for ticker in combined if ticker))

    def resolve_scan_symbols(universe_key: str, raw_custom) -> list[str]:
        base_symbols = market_universe_symbols(universe_key)
        custom_symbols, _ = parse_symbol_list(raw_custom, max_symbols=300) if raw_custom else ([], [])
        if universe_key == "custom":
            combined = custom_symbols
        else:
            combined = custom_symbols + list(base_symbols)
        symbols = []
        for ticker in combined:
            normalized, _ = resolve_symbol(ticker)
            if normalized and normalized not in symbols:
                symbols.append(normalized)
        try:
            max_positions = int(input.portfolio_max_positions())
        except Exception:
            max_positions = 20
        scan_limit = max(96, min(240, max_positions * 8))
        if universe_key != "all_us" or len(symbols) <= scan_limit:
            return symbols[:scan_limit] or DEFAULT_UNIVERSE

        # Keep explicitly requested names and liquid anchors, then sample across
        # the full listed directory so an all-US build is not dominated by the
        # first alphabetic/mainstream block.
        pinned = []
        liquid_anchors = MARKET_UNIVERSE_SYMBOLS.get("liquid", [])
        for ticker in custom_symbols + liquid_anchors:
            if ticker in symbols and ticker not in pinned:
                pinned.append(ticker)
        pinned = pinned[: min(len(pinned), max(12, scan_limit // 3))]
        remaining = [ticker for ticker in symbols if ticker not in pinned]
        slots = max(0, scan_limit - len(pinned))
        if slots and remaining:
            phase = max(0, portfolio_click_count.get() - 1)
            step = len(remaining) / slots
            sampled = []
            for index in range(slots):
                position = int(((index + 0.5) * step + phase * 17) % len(remaining))
                ticker = remaining[position]
                if ticker not in sampled:
                    sampled.append(ticker)
            pinned.extend(sampled)
        return pinned[:scan_limit] or DEFAULT_UNIVERSE

    @reactive.Effect
    def _sync_shared_market_subscriptions():
        reactive.invalidate_later(2)
        symbols = {"TSLA", "NVDA", "AAPL", "MSFT", "SPY", "QQQ", chart_symbol()}
        symbols.update(watchlist_symbols()[:96])
        for frame in (read_portfolio_trades(), read_owned_manual_trades()):
            if not frame.empty and "symbol" in frame.columns:
                if "status" in frame.columns:
                    frame = frame[frame["status"].fillna("").astype(str).str.upper().eq("OPEN")]
                symbols.update(frame["symbol"].dropna().astype(str).str.upper().tolist())
        MARKET_DATA_HUB.subscribe(realtime_client_id, sorted(symbols))

    @reactive.Effect
    def _bridge_selected_market_events():
        """Invalidate technical calculations only when the selected quote changes."""
        reactive.invalidate_later(0.25)
        selected = chart_symbol() or "TSLA"
        snapshot = MARKET_DATA_HUB.snapshot(selected)
        marker = (snapshot.sequence, snapshot.received_time) if snapshot else None
        if marker != selected_market_event_marker["value"]:
            selected_market_event_marker["value"] = marker
            selected_market_event_tick.set(selected_market_event_tick.get() + 1)

    @render.ui
    def portfolio_universe_status():
        if not on_portfolio_subpage("Build & Live"):
            return ui.div()
        zh = input.language() == "zh"
        background_scan_tick.get()
        full_count = len(portfolio_full_universe_symbols())
        opportunities = portfolio_opportunities_frame.get()
        cache_info = scan_cache_status(full_count, float(optional_input("scan_cache_hours", 48)))
        screen_info = full_market_screen_status(full_count, 300)
        candidate_count = len(opportunities) if not opportunities.empty else 0
        if zh:
            text = (
                f"完整市场筛选 {int(screen_info.get('row_count', 0) or 0):,}/{full_count:,} 只；"
                f"其中 {int(screen_info.get('available_count', 0) or 0):,} 只有可用报价，"
                f"{cache_info['fresh_count']:,} 只有最新深度分析，当前 {candidate_count:,} 个已排序候选。"
            )
            note = "每只股票先经过 Schwab 全市场报价筛选；动态候选再进入新闻、K 线、技术指标、机器学习和进化模型。"
        else:
            text = (
                f"Full-market screen {int(screen_info.get('row_count', 0) or 0):,}/{full_count:,}; "
                f"{int(screen_info.get('available_count', 0) or 0):,} usable quotes, "
                f"{cache_info['fresh_count']:,} fresh deep analyses, and {candidate_count:,} ranked candidates."
            )
            note = "Every symbol enters the Schwab quote screen first; dynamic candidates then receive news, K-line, technical, ML, and evolution analysis."
        return ui.div(
            ui.span(text),
            ui.span(note, class_="muted"),
            class_="compact-status",
        )

    @render.ui
    def portfolio_index_context():
        if not on_portfolio_subpage("Build & Live"):
            return ui.div()
        zh = input.language() == "zh"
        rows = []
        for ticker in ("SPY", "QQQ", "IWM", "VXX"):
            try:
                result = load_market_data(ticker, 30, "daily")
                data = result.data.dropna(subset=["Close"]).tail(6)
                if data.empty:
                    continue
                last = float(data["Close"].iloc[-1])
                first = float(data["Close"].iloc[0])
                change = last / first - 1 if first else 0.0
                rows.append((ticker, last, change))
            except Exception:
                continue
        if not rows:
            return ui.div(
                ui.div("指数环境暂不可用" if zh else "Index context is temporarily unavailable", class_="empty-title"),
                ui.div("AI 构建仍会等待可用行情，而不会使用虚构价格。" if zh else "AI build will wait for usable quotes and will not invent prices."),
                class_="empty-state",
            )
        return ui.div(
            *[
                ui.div(
                    ui.div(ticker, class_="k"),
                    ui.div(f"${price:,.2f}  {change:+.2%}", class_="v"),
                    class_="index-item",
                )
                for ticker, price, change in rows
            ],
            class_="index-context",
        )

    @render.ui
    def background_scan_status():
        if not on_main_nav("Admin / Developer"):
            return ui.div()
        zh = input.language() == "zh"
        background_scan_tick.get()
        full_count = len(portfolio_full_universe_symbols())
        status = scan_cache_status(full_count, float(input.scan_cache_hours() or 48))
        screen_status = full_market_screen_status(full_count, 300)
        enabled = bool(input.background_scan_enabled())
        state = "RUNNING" if background_scan_busy.get() or bool(status.get("running")) else "ON" if enabled else "PAUSED"
        state_label = {"RUNNING": "运行中", "ON": "已开启", "PAUSED": "已暂停"}.get(state, state) if zh else state
        if zh:
            scanner_message = (
                "后台扫描器正在处理下一批股票，扫描期间仍可继续使用其他功能。"
                if state == "RUNNING"
                else "后台全市场扫描已开启，系统会按照设定的间隔继续补充缓存。"
                if state == "ON"
                else "后台全市场扫描已暂停。"
            )
        else:
            scanner_message = background_scan_message.get()
        return ui.div(
            ui.div(
                ui.div(ui.div("扫描器" if zh else "Scanner", class_="k"), ui.div(state_label, class_="v"), class_="status-pill"),
                ui.div(ui.div("股票目录" if zh else "Directory", class_="k"), ui.div(f"{full_count:,}", class_="v"), class_="status-pill"),
                ui.div(ui.div("全市场筛选" if zh else "Market screened", class_="k"), ui.div(f"{int(screen_status.get('row_count', 0) or 0):,}", class_="v"), class_="status-pill"),
                ui.div(ui.div("可用报价" if zh else "Usable quotes", class_="k"), ui.div(f"{int(screen_status.get('available_count', 0) or 0):,}", class_="v"), class_="status-pill"),
                ui.div(ui.div("已缓存" if zh else "Cached", class_="k"), ui.div(f"{status['cached_count']:,}", class_="v"), class_="status-pill"),
                ui.div(ui.div("有效缓存" if zh else "Fresh", class_="k"), ui.div(f"{status['fresh_count']:,}", class_="v"), class_="status-pill"),
                class_="status-row",
            ),
            ui.div(scanner_message, class_="portfolio-view"),
            ui.div(
                (
                    f"深度探索游标 {int(status.get('deep_cursor', 0) or 0):,}；已完成探索轮次：{int(status.get('deep_cycle', 0) or 0)}。"
                    "所有股票先进入完整报价筛选；事件、流动性领跑者与轮换探索标的再进入深度模型，结果会跨重启保留。"
                    if zh
                    else f"Deep exploration cursor {int(status.get('deep_cursor', 0) or 0):,}; completed exploration cycles: {int(status.get('deep_cycle', 0) or 0)}. "
                    "Every symbol enters the complete quote screen first; event/liquidity leaders and rotating exploration names then receive deep analysis. Results persist across restarts."
                ),
                class_="control-help",
            ),
        )

    @render.ui
    def symbol_guard_status():
        rejected = rejected_custom_symbols()
        primary = symbol()
        universe = watchlist_symbols()
        universe_key = str(input.market_universe() or "all_us")
        full_screen = full_market_screen_status(len(market_universe_symbols("all_us")), 300)
        zh = input.language() == "zh"
        items = [
            ui.span(f"主图股票：{primary}" if zh else f"Primary: {primary}", class_="ok"),
            ui.span(
                (
                    f"全市场筛选：{int(full_screen.get('row_count', 0) or 0):,} 只"
                    if universe_key == "all_us"
                    else f"重点查看范围：{len(universe)} 只"
                )
                if zh
                else (
                    f"Full-market screen: {int(full_screen.get('row_count', 0) or 0):,} symbols"
                    if universe_key == "all_us"
                    else f"Focused view: {len(universe)} symbols"
                ),
                class_="ok",
            ),
        ]
        primary_error = primary_symbol_error()
        if primary_error:
            error_text = str(primary_error)
            if zh:
                error_text = error_text.replace("free-text company names are not accepted as tickers:", "不能把公司全名直接当作股票代码：")
                error_text = error_text.replace("invalid symbol input:", "股票代码输入无效：")
                error_text = error_text.replace("rejected invalid symbol:", "已拒绝无效股票代码：")
                error_text = "输入为空" if error_text == "empty" else error_text
            items.append(ui.span(f"主图备用状态：{error_text}" if zh else f"Primary fallback: {error_text}", class_="warn"))
        if rejected:
            items.append(ui.span(("已拒绝：" if zh else "Rejected: ") + ", ".join(rejected[:5]), class_="warn"))
        else:
            items.append(ui.span("股票代码验证通过" if zh else "Symbol validation clean", class_="ok"))
        return ui.div(*items, class_="symbol-guard")

    @reactive.Calc
    def market_data():
        refresh_tick.get()
        if on_main_nav("Technical Signals"):
            selected_market_event_tick.get()
        if not initial_data_requested["value"]:
            return MarketResult(data=empty_price_frame(), source="Waiting for refresh", interval=str(input.interval()), status=[])
        try:
            return load_market_data(chart_symbol() or "TSLA", int(input.days() or 420), str(input.interval() or "hour"))
        except Exception as exc:
            return MarketResult(
                data=empty_price_frame(),
                source="No active market data provider",
                interval=str(input.interval()),
                status=[{"provider": "all market data providers", "status": f"failed: {exc}"}],
            )

    @reactive.Calc
    def news_data():
        refresh_tick.get()
        if not initial_data_requested["value"]:
            return pd.DataFrame(), 0.0, "", "Waiting for refresh", []
        try:
            limit = int(input.news_limit() or 10)
            result = fetch_multi_source_news(chart_symbol() or "TSLA", max(1, limit // 5))
            items = result.items[:limit]
            source = "Multi-source news providers"
            status = result.status
        except Exception as exc:
            items = []
            source = f"No live news provider returned data: {exc}"
            status = [{"provider": "all news providers", "status": str(exc)}]
        news_df, score, keywords = score_news(items)
        return news_df, score, keywords, source, status

    @reactive.Calc
    def watchlist_news_data():
        refresh_tick.get()
        rows = []
        statuses = []

        def load_symbol_news(ticker: str):
            try:
                result = fetch_multi_source_news(ticker, 1)
                _, score, _ = score_news(result.items[:5])
                symbol_rows = []
                for item in result.items[:5]:
                    symbol_rows.append({**item, "symbol": ticker, "aggregate_symbol_score": round(score, 3)})
                active_count = sum("active" in row["status"] for row in result.status)
                return ticker, symbol_rows, f"{ticker}: {active_count} active sources"
            except Exception as exc:
                return ticker, [], f"{ticker}: failed - {exc}"

        symbols = []
        for ticker in [symbol(), *watchlist_symbols()]:
            clean = str(ticker or "").upper()
            if clean and clean not in symbols:
                symbols.append(clean)
            if len(symbols) >= 8:
                break
        with ThreadPoolExecutor(max_workers=min(4, max(1, len(symbols)))) as executor:
            futures = [executor.submit(load_symbol_news, ticker) for ticker in symbols]
            for future in as_completed(futures):
                _, symbol_rows, status = future.result()
                rows.extend(symbol_rows)
                statuses.append(status)
        frame = pd.DataFrame(rows)
        if not frame.empty:
            cols = ["symbol", "title", "source", "provider", "published", "latency", "aggregate_symbol_score", "link"]
            frame = frame[[col for col in cols if col in frame.columns]]
        return frame, "; ".join(statuses)

    @reactive.Calc
    def home_hot_news_data():
        refresh_tick.get()
        ticker = chart_symbol() or "TSLA"
        try:
            result = fetch_multi_source_news(ticker, max(1, int(input.news_limit() or 10) // 3))
            _, score, _ = score_news(result.items[:8])
            rows = [
                {**item, "symbol": ticker, "aggregate_symbol_score": round(score, 3)}
                for item in result.items[:8]
            ]
            frame = pd.DataFrame(rows)
            if not frame.empty:
                cols = ["symbol", "title", "source", "provider", "published", "latency", "aggregate_symbol_score", "link"]
                frame = frame[[col for col in cols if col in frame.columns]]
            active_count = sum("active" in row["status"] for row in result.status)
            return frame, f"{ticker}: {active_count} active sources"
        except Exception as exc:
            return pd.DataFrame(), f"{ticker}: failed - {exc}"

    @reactive.Calc
    def feature_data():
        result = market_data()
        _, news_score, _, _, _ = news_data()
        prices = result.data
        if prices.empty:
            return prices
        return add_indicators(prices, news_score)

    @reactive.Calc
    def model_outputs():
        return train_models(feature_data())

    @reactive.Calc
    def signal_snapshot():
        df = feature_data()
        clean = df.dropna()
        if clean.empty:
            last = pd.Series({"Close": math.nan, "ret_5d": 0.0, "vol_20": 0.0, "rsi_14": 50.0})
            return last, 0.5, "Pending", "Market data is temporarily unavailable for the selected symbol."
        _, _, ensemble = model_outputs()
        last = clean.tail(1).iloc[0]
        prob = ensemble_probability(ensemble)
        label, advice = risk_label(prob, float(last["vol_20"]), float(last["rsi_14"]))
        return last, prob, label, advice

    @reactive.Calc
    def strategy_signals():
        _, news_score, _, _, _ = news_data()
        _, prob, _, _ = signal_snapshot()
        return generate_strategy_signals(feature_data(), news_score, prob)

    @render.ui
    def metrics():
        reactive.invalidate_later(1)
        last, prob, label, advice = signal_snapshot()
        zh = input.language() == "zh"
        change_5d = float(last["ret_5d"])
        selected_symbol = chart_symbol() or "TSLA"
        official_close, _ = MARKET_DATA_HUB.reference_close(selected_symbol)
        close_text = f"${official_close:.2f}" if official_close is not None else ("正在载入" if zh else "Loading")
        close_hint = (
            f"{selected_symbol} · Schwab 正式收盘"
            if zh
            else f"{selected_symbol} · Schwab official close"
        )
        label_zh = {
            "Pending": "暂不可用",
            "High": "高风险",
            "Constructive": "偏积极",
            "Defensive": "偏防御",
            "Neutral": "中性",
        }
        advice_zh = {
            "Market data is temporarily unavailable for the selected symbol.": "当前正式 Schwab 行情授权不可用，系统正在使用备用行情源。",
            "Volatility or RSI is in an extreme zone; reduce exposure or wait for confirmation.": "波动率或 RSI 处于极端区域，建议降低仓位或等待确认。",
            "The model ensemble is constructive; use position sizing and stops.": "模型组合判断偏积极，但仍应控制仓位并设置止损。",
            "Upside probability is low; observe, reduce exposure, or wait for a clearer signal.": "上涨概率偏低，建议观察、降低敞口或等待更清晰的信号。",
            "Signal strength is not high enough; use small size or stay flat.": "信号强度不足，建议小仓位或保持空仓。",
        }
        return ui.div(
            ui.div(
                ui.div(ui.div("上一交易日收盘" if zh else "Previous Close", class_="label"), ui.div(close_text, class_="value"), ui.div(close_hint, class_="hint"), class_="metric"),
                ui.div(ui.div("5日收益" if zh else "5D Return", class_="label"), ui.div(f"{change_5d:.2%}", class_="value"), ui.div("近期动量" if zh else "recent momentum", class_="hint"), class_="metric"),
                ui.div(ui.div("集成上涨概率" if zh else "Ensemble Up Prob", class_="label"), ui.div(f"{prob:.1%}", class_="value"), ui.div("未来5个交易日" if zh else "next 5 trading days", class_="hint"), class_="metric"),
                ui.div(ui.div("风险模式" if zh else "Risk Mode", class_="label"), ui.div(label_zh.get(label, label) if zh else label, class_="value"), ui.div(advice_zh.get(advice, advice) if zh else advice, class_="hint"), class_="metric"),
                class_="metric-grid",
            ),
            ui.br(),
        )

    def technical_price_figure(df: pd.DataFrame, empty_message: str) -> go.Figure:
        required_price = {"Date", "Open", "High", "Low", "Close", "Volume"}
        required_indicators = {"ma_20", "ma_50", "ema_12", "bb_upper", "bb_lower", "macd_hist", "macd", "macd_signal"}
        if df.empty or not required_price.issubset(df.columns):
            fig = go.Figure()
            fig.add_annotation(text=empty_message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(size=15, color="#8aa394"))
            fig.update_layout(
                height=360,
                margin=dict(l=20, r=20, t=20, b=20),
                paper_bgcolor="#07110c",
                plot_bgcolor="#07110c",
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
            )
            return fig
        if not required_indicators.issubset(df.columns):
            df = add_indicators(df, 0.0)
        if not required_indicators.issubset(df.columns):
            return technical_price_figure(pd.DataFrame(), empty_message)
        x_dates = np.array(pd.to_datetime(df["Date"], errors="coerce").dt.to_pydatetime())
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            row_heights=[0.72, 0.28],
            vertical_spacing=0.04,
        )
        fig.add_trace(
            go.Candlestick(
                x=x_dates,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="OHLC",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(go.Scatter(x=x_dates, y=df["ma_20"], name="MA 20", line=dict(width=1.5, color="#ff6b4a")), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_dates, y=df["ma_50"], name="MA 50", line=dict(width=1.5, color="#33c68a")), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_dates, y=df["ema_12"], name="EMA 12", line=dict(width=1.1, color="#a875ff")), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_dates, y=df["bb_upper"], name="BB Upper", line=dict(width=1, dash="dot", color="#94a3b8")), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_dates, y=df["bb_lower"], name="BB Lower", line=dict(width=1, dash="dot", color="#94a3b8")), row=1, col=1)
        fig.add_trace(go.Bar(x=x_dates, y=df["Volume"], name="Volume", marker_color="#648274", opacity=0.55), row=2, col=1)
        fig.add_trace(go.Bar(x=x_dates, y=df["macd_hist"], name="MACD Hist", marker_color="#2563eb", opacity=0.45), row=2, col=1)
        fig.add_trace(go.Scatter(x=x_dates, y=df["macd"], name="MACD", line=dict(width=1.2, color="#e7f8ee")), row=2, col=1)
        fig.add_trace(go.Scatter(x=x_dates, y=df["macd_signal"], name="MACD Signal", line=dict(width=1.2, color="#ff6b6b")), row=2, col=1)
        fig.update_layout(
            height=620,
            margin=dict(l=20, r=20, t=28, b=20),
            xaxis_rangeslider_visible=False,
            template="plotly_dark",
            paper_bgcolor="#07110c",
            plot_bgcolor="#07110c",
            font=dict(color="#c3d8ca"),
            legend=dict(orientation="h", bgcolor="rgba(0,0,0,0)"),
        )
        fig.update_xaxes(type="date", tickformat="%b %d<br>%Y", gridcolor="rgba(143,184,162,.14)")
        fig.update_yaxes(gridcolor="rgba(143,184,162,.14)")
        return fig

    @render_plotly
    def price_chart():
        if not on_main_nav("Technical Signals"):
            return go.Figure()
        message = "暂无可用行情。请刷新数据或重新连接 Schwab 行情权限。" if input.language() == "zh" else "No market data available. Refresh data or reconnect Schwab market access."
        return technical_price_figure(feature_data(), message)

    @render_plotly
    def price_chart_admin():
        message = "技术图表暂无可用行情。" if input.language() == "zh" else "No market data available for the technical chart."
        return technical_price_figure(feature_data(), message)

    @render.text
    def data_source():
        market = market_data()
        _, _, _, news_source, _ = news_data()
        if input.language() == "zh":
            interval_labels = {"hour": "小时 K 线", "minute": "分钟 K 线", "daily": "日 K 线"}
            interval = interval_labels.get(str(market.interval), str(market.interval))
            return f"价格来源：{zh_market_source(market.source)}。周期：{interval}。新闻来源：{zh_market_source(news_source)}。"
        return f"Price source: {market.source}. Interval: {market.interval}. News source: {news_source}."

    def indicator_explanation(name: str, interpretation: str, zh: bool) -> str:
        key = name.lower()
        if zh:
            explanations = {
                "macd": "看短期动能。MACD 高于信号线偏强，低于信号线偏弱。",
                "macd signal": "这是 MACD 的参考线，本身不单独下结论，主要用来判断 MACD 是否上穿/下穿。",
                "macd histogram": "看动能变化速度。柱子变强代表动能扩张，变弱代表买卖力量在降温。",
                "rsi 14": "看是否过热或过冷。低于 30 常见于超卖，高于 70 常见于超买。",
                "ema 12": "短期趋势线。它反应更快，常用来判断短线方向。",
                "ema 26": "较慢的趋势线。和 EMA 12 对比能看短线是否正在转强或转弱。",
                "bollinger %b": "看价格在布林带里的位置。靠近上轨代表偏高，靠近下轨代表偏低。",
                "bollinger width": "看波动范围是否放大。带宽越大，价格越容易大幅波动。",
                "atr %": "看风险幅度。数值越高，说明这只股票近期波动越大。",
                "vwap gap": "看价格相对成交均价的位置。低于 VWAP 通常说明上方有压力，高于 VWAP 说明买盘更强。",
                "stochastic k": "短线超买超卖指标，适合辅助判断短期反弹或回落风险。",
                "adx 14": "看趋势强度，不看方向。ADX 高说明趋势更明显，方向要结合均线和价格判断。",
                "volume z": "看成交量是否异常。放量通常代表资金关注度上升，但方向要结合价格。",
            }
            return explanations.get(key, f"当前解释为 {interpretation}，用于辅助 AI 判断方向和风险。")
        explanations = {
            "macd": "Short-term momentum. Above the signal line is constructive; below it is weak.",
            "macd signal": "Reference line for MACD. It matters most when MACD crosses above or below it.",
            "macd histogram": "Momentum speed. Expanding bars mean stronger momentum; weakening bars mean fading pressure.",
            "rsi 14": "Overbought/oversold gauge. Below 30 is often oversold; above 70 is often overbought.",
            "ema 12": "Fast trend line. It reacts quickly and helps read short-term direction.",
            "ema 26": "Slower trend line. Compare it with EMA 12 to see whether momentum is improving or fading.",
            "bollinger %b": "Shows where price sits inside the Bollinger band. Near the upper band is extended; near the lower band is discounted.",
            "bollinger width": "Volatility range. Wider bands mean the stock can move more sharply.",
            "atr %": "Risk range. Higher values mean larger recent price swings.",
            "vwap gap": "Price versus average traded price. Below VWAP means overhead pressure; above VWAP means stronger demand.",
            "stochastic k": "Short-term overbought/oversold tool for bounce or pullback risk.",
            "adx 14": "Trend strength only. High ADX means a stronger trend; direction comes from price and moving averages.",
            "volume z": "Volume abnormality. Spikes mean attention is rising, but direction still depends on price action.",
        }
        return explanations.get(key, f"{interpretation} is one supporting input for AI direction and risk.")

    def bias_explanation(component: str, bias: str, zh: bool) -> str:
        component_key = component.lower()
        if zh:
            details = {
                "trend": "综合均线方向，判断大方向是顺风还是逆风。",
                "macd": "判断短线动能。如果偏空，AI 会降低追多权重或考虑防守。",
                "rsi": "判断是否过热/过冷，避免在极端位置盲目追涨杀跌。",
                "bollinger": "判断价格是否贴近波动边界，帮助识别突破或回撤风险。",
                "vwap": "判断当前价格是否站上成交均价，是盘中强弱的重要参考。",
                "adx": "判断趋势有没有力度。ADX 高时，顺势策略更有意义。",
            }
            return f"{details.get(component_key, '这是综合评分的一部分。')}当前结果：{bias}。"
        details = {
            "trend": "Combines moving averages to judge whether the broader direction is supportive or hostile.",
            "macd": "Reads short-term momentum. Bearish MACD reduces aggressive long conviction.",
            "rsi": "Checks whether price is stretched, so the AI avoids chasing extremes.",
            "bollinger": "Checks whether price is near volatility boundaries and vulnerable to a reversal.",
            "vwap": "Shows whether price is above or below the market's average traded level.",
            "adx": "Measures trend strength. High ADX makes trend-following signals more meaningful.",
        }
        return f"{details.get(component_key, 'One component in the combined technical score.')} Current read: {bias}."

    @render.ui
    def technical_plain_read():
        if not on_main_nav("Technical Signals"):
            return ui.div()
        zh = input.language() == "zh"
        df = feature_data()
        if df.empty:
            return ui.div("暂无足够 K 线数据，无法解释技术信号。" if zh else "Not enough K-line data to explain technical signals yet.", class_="empty-state")
        row = df.tail(1).iloc[0]
        score_frame = technical_score_snapshot(feature_data())
        score_sum = float(score_frame["score"].sum()) if not score_frame.empty and "score" in score_frame else 0.0
        if score_sum >= 2:
            tone = "偏多" if zh else "Bullish"
            tone_class = "tone"
            headline = "技术面整体偏多，但仍要看新闻和风险控制。" if zh else "The technical setup is mostly bullish, but it still needs news and risk confirmation."
        elif score_sum <= -2:
            tone = "偏空 / 风险偏高" if zh else "Bearish / Risk"
            tone_class = "tone risk"
            headline = "技术面整体偏弱，AI 应该降低仓位、等待确认，或优先考虑防守/做空策略。" if zh else "The technical setup is weak; AI should reduce size, wait for confirmation, or favor defensive/short-biased strategies."
        else:
            tone = "混合 / 观望" if zh else "Mixed / Watch"
            tone_class = "tone mixed"
            headline = "多空信号互相打架，AI 不应该只靠技术面重仓下注。" if zh else "Bullish and bearish signals are mixed; AI should not size aggressively from technicals alone."

        macd_note = (
            "MACD 在信号线下方，说明短期动能偏弱。"
            if row.get("macd", 0) < row.get("macd_signal", 0)
            else "MACD 在信号线上方，说明短期动能偏强。"
        )
        rsi = float(row.get("rsi_14", 50) or 50)
        if rsi <= 30:
            rsi_note = "RSI 已到超卖区，短线可能有反弹，但也可能说明下跌趋势很强。"
        elif rsi >= 70:
            rsi_note = "RSI 已到超买区，短线追高风险变大。"
        else:
            rsi_note = "RSI 在中性区，暂时没有明显极端超买/超卖。"
        vwap_note = (
            "价格低于 VWAP，说明当前成交均价上方有压力。"
            if row.get("vwap_gap", 0) < 0
            else "价格高于 VWAP，说明当前买盘承接相对更强。"
        )
        adx_note = (
            "ADX 较高，说明现在有趋势；如果方向是跌，风险会被放大。"
            if row.get("adx_14", 0) >= 25
            else "ADX 较低，说明趋势不强，容易震荡。"
        )
        if not zh:
            macd_note = "MACD is below its signal line, so short-term momentum is weak." if row.get("macd", 0) < row.get("macd_signal", 0) else "MACD is above its signal line, so short-term momentum is improving."
            if rsi <= 30:
                rsi_note = "RSI is oversold. A bounce is possible, but it can also mean the downtrend is strong."
            elif rsi >= 70:
                rsi_note = "RSI is overbought, so chasing strength carries higher risk."
            else:
                rsi_note = "RSI is neutral, with no extreme overbought/oversold condition."
            vwap_note = "Price is below VWAP, so overhead pressure is present." if row.get("vwap_gap", 0) < 0 else "Price is above VWAP, suggesting stronger intraday demand."
            adx_note = "ADX is high, so the market is trending; if the direction is down, risk is amplified." if row.get("adx_14", 0) >= 25 else "ADX is low, so the move is more likely choppy than strongly trending."

        bullets = [
            ("MACD", macd_note),
            ("RSI", rsi_note),
            ("VWAP", vwap_note),
            ("ADX", adx_note),
        ]
        return ui.div(
            ui.div(
                ui.div("Overall read" if not zh else "整体判断", class_="news-meta"),
                ui.div(tone, class_=tone_class),
                ui.div(headline, class_="portfolio-view"),
                class_="summary",
            ),
            ui.div(
                *[ui.div(ui.tags.strong(label + ": "), text, class_="bullet") for label, text in bullets],
                class_="bullets",
            ),
            class_="technical-read",
        )

    @render.ui
    def technical_indicator_table():
        if not on_main_nav("Technical Signals"):
            return ui.div()
        zh = input.language() == "zh"
        frame = latest_indicator_snapshot(feature_data())
        if frame.empty or "message" in frame.columns:
            return ui.div("暂无技术指标。" if zh else "No technical indicator snapshot available yet.", class_="muted")
        cards = [
            ui.div(
                ui.div(str(row.indicator), class_="k"),
                ui.div(str(row.value), class_="v"),
                ui.div(localize_cell_zh(str(row.interpretation)) if zh else str(row.interpretation), class_="n"),
                ui.div(indicator_explanation(str(row.indicator), str(row.interpretation), zh), class_="explain"),
                class_="signal-card",
            )
            for row in frame.itertuples()
        ]
        return ui.div(*cards, class_="signal-grid")

    @render.ui
    def technical_score_table():
        if not on_main_nav("Technical Signals"):
            return ui.div()
        zh = input.language() == "zh"
        frame = technical_score_snapshot(feature_data())
        if frame.empty or "message" in frame.columns:
            return ui.div("暂无技术评分。" if zh else "No technical score available yet.", class_="muted")
        cards = [
            ui.div(
                ui.div(localize_cell_zh(str(row.component)) if zh else str(row.component), class_="k"),
                ui.div(localize_cell_zh(str(row.bias)) if zh else str(row.bias), class_="v"),
                ui.div(f"评分 {row.score}" if zh else f"Score {row.score}", class_="n"),
                ui.div(bias_explanation(str(row.component), str(row.bias), zh), class_="explain"),
                class_="signal-card",
            )
            for row in frame.itertuples()
        ]
        return ui.div(*cards, class_="signal-grid")

    @render.data_frame
    def technical_indicator_table_admin():
        return localized_data_grid(latest_indicator_snapshot(feature_data()), filters=True, height="420px")

    @render.data_frame
    def technical_score_table_admin():
        return localized_data_grid(technical_score_snapshot(feature_data()), filters=True, height="360px")

    @render.text
    def keyword_summary():
        _, score, keywords, source, _ = news_data()
        direction = "bullish" if score > 0.15 else "bearish" if score < -0.15 else "neutral"
        if input.language() == "zh":
            direction_zh = {"bullish": "偏多", "bearish": "偏空", "neutral": "中性"}[direction]
            keyword_text = keywords or "暂无明显高频关键词"
            return f"新闻来源：{zh_market_source(source)}。综合情绪：{direction_zh}（{score:.3f}）。热门关键词：{keyword_text}。"
        return f"News source: {source}. Aggregate sentiment is {direction} ({score:.3f}). Top keywords: {keywords}."

    @render.data_frame
    def news_table():
        news_df, _, _, _, _ = news_data()
        return localized_data_grid(news_df, filters=True, height="430px")

    @render.text
    def watchlist_note():
        _, note = watchlist_news_data()
        if input.language() == "zh":
            return f"监控范围：{', '.join(watchlist_symbols())}。{zh_dynamic_message(note)}"
        return f"Monitoring: {', '.join(watchlist_symbols())}. {note}"

    @render.ui
    def watchlist_news_table():
        if not on_main_nav("Watchlist Monitor"):
            return ui.div()
        frame, _ = watchlist_news_data()
        if frame.empty:
            return ui.div(
                ui.div("暂无股票新闻" if input.language() == "zh" else "No stock news available yet", class_="empty-title"),
                ui.div("系统会自动使用当前可用的新闻 API 和 RSS 备用源。" if input.language() == "zh" else "The app automatically uses configured news APIs and available RSS fallbacks."),
                class_="empty-state",
            )
        items = []
        for row in frame.head(40).itertuples(index=False):
            title = str(getattr(row, "title", "Untitled news"))
            link = str(getattr(row, "link", "") or "#")
            meta = " | ".join(
                value
                for value in (
                    str(getattr(row, "symbol", "")),
                    str(getattr(row, "source", "")),
                    str(getattr(row, "provider", "")),
                    str(getattr(row, "published", "")),
                )
                if value
            )
            items.append(
                ui.div(
                    ui.tags.a(title, href=link, target="_blank"),
                    ui.div(meta, class_="news-meta"),
                    class_="news-item",
                )
            )
        return ui.div(*items, class_="news-feed")

    def evolution_config() -> EvolutionConfig:
        return EvolutionConfig(
            horizon_bars=int(optional_input("evolution_horizon", 5)),
            min_move=float(optional_input("evolution_min_move", 0.002)),
            bootstrap_bars=int(optional_input("evolution_bootstrap", 220)),
        )

    @reactive.Effect
    @reactive.event(input.run_evolution)
    def _run_evolution():
        if not is_admin():
            return
        _, news_score, _, _, _ = news_data()
        _, prob, _, _ = signal_snapshot()
        registry, predictions, current, decision = run_evolution_cycle(
            symbol=symbol(),
            features=feature_data(),
            news_score=news_score,
            ensemble_probability=prob,
            config=evolution_config(),
        )
        evolution_registry_frame.set(registry)
        evolution_current_frame.set(current)
        evolution_decision_frame.set(decision)
        resolved = len(predictions[predictions["status"] == "resolved"]) if not predictions.empty else 0
        pending = len(predictions[predictions["status"] == "pending"]) if not predictions.empty else 0
        evolution_message.set(
            f"Evolution cycle complete for {symbol()}: {len(current)} new/current model predictions, {resolved} resolved, {pending} pending."
        )

    @render.text
    def evolution_status():
        message = evolution_message.get()
        if input.language() != "zh":
            return message
        if message == "AI evolution engine is ready. Run a cycle to update model weights.":
            return "AI 进化引擎已就绪。运行一次进化周期即可更新模型权重。"
        match = re.search(r"Evolution cycle complete for ([A-Z0-9.]+): (\d+) new/current model predictions, (\d+) resolved, (\d+) pending", message)
        if match:
            return f"{match.group(1)} 的进化周期已完成：{match.group(2)} 条新增或当前模型预测，{match.group(3)} 条已验证，{match.group(4)} 条等待验证。"
        return zh_dynamic_message(message)

    @render.data_frame
    def evolution_decision_table():
        frame = evolution_decision_frame.get()
        if frame.empty:
            predictions = read_predictions()
            frame = evolved_ensemble_decision(predictions[predictions["symbol"] == symbol()] if not predictions.empty else predictions, read_registry())
        return localized_data_grid(frame, height="240px")

    @render.data_frame
    def evolution_registry_table():
        frame = evolution_registry_frame.get()
        return localized_data_grid(frame, filters=True, height="360px")

    @render.data_frame
    def evolution_current_prediction_table():
        frame = evolution_current_frame.get()
        if frame.empty:
            return localized_data_grid(pd.DataFrame({"message": ["No current evolution predictions yet."]}), height="320px")
        cols = ["model_name", "prediction", "action", "confidence", "entry_price", "horizon_bars", "rationale", "news_score", "ensemble_probability"]
        return localized_data_grid(frame[[col for col in cols if col in frame.columns]], filters=True, height="360px")

    @render.data_frame
    def evolution_memory_table():
        predictions = read_predictions()
        if predictions.empty:
            return localized_data_grid(pd.DataFrame({"message": ["No prediction memory yet."]}), height="420px")
        frame = predictions[predictions["symbol"] == symbol()].tail(200)
        cols = ["created_at", "model_name", "prediction", "action", "confidence", "entry_price", "status", "exit_price", "realized_return", "correct", "rationale"]
        return localized_data_grid(frame[[col for col in cols if col in frame.columns]], filters=True, height="520px")

    def collect_agent_rows_for_symbols(
        symbols: list[str],
        history_days: int | None = None,
        kline_interval: str | None = None,
        evo_config: EvolutionConfig | None = None,
    ):
        rows = []
        prices = {}
        errors = []
        selected_days = min(int(history_days if history_days is not None else input.days()), 240)
        selected_interval = str(kline_interval if kline_interval is not None else input.interval())
        selected_evolution_config = evo_config or evolution_config()
        for ticker in symbols:
            try:
                market = load_market_data(ticker, selected_days, selected_interval)
                prices[ticker] = float(market.data.dropna().tail(1)["Close"].iloc[0])
                try:
                    news_result = fetch_multi_source_news(ticker, 1)
                    scored_news, news_score, news_keywords = score_news(news_result.items[:8])
                    news_headlines = " || ".join(
                        str(item.get("title", "")).strip() for item in news_result.items[:8] if str(item.get("title", "")).strip()
                    )
                    news_count = len(scored_news)
                except Exception:
                    news_score = 0.0
                    news_keywords = ""
                    news_headlines = ""
                    news_count = 0
                features = add_indicators(market.data, news_score)
                latest_features = features.dropna().tail(1)
                atr_pct = float(latest_features["atr_pct"].iloc[0]) if not latest_features.empty and "atr_pct" in latest_features else 0.03
                volatility = float(latest_features["vol_20"].iloc[0]) if not latest_features.empty and "vol_20" in latest_features else 0.0
                _, _, ensemble = train_models(features)
                prob = ensemble_probability(ensemble)
                _, _, _, evolved_decision = run_evolution_cycle(
                    symbol=ticker,
                    features=features,
                    news_score=news_score,
                    ensemble_probability=prob,
                    config=selected_evolution_config,
                )
                decision_items = dict(zip(evolved_decision["item"], evolved_decision["value"])) if not evolved_decision.empty else {}
                evolved_score = float(str(decision_items.get("Evolved score", "0")).replace("%", "") or 0)
                evolved_label = str(decision_items.get("Decision", "NEUTRAL / HOLD"))
                signals = generate_strategy_signals(features, news_score, prob)
                for signal in signals.itertuples():
                    rows.append(
                        {
                            "symbol": ticker,
                            "agent": signal.strategy,
                            "action": signal.action,
                            "target_position": signal.target_position,
                            "confidence": signal.confidence,
                            "reason": signal.reason,
                            "market_source": market.source,
                            "news_score": round(news_score, 3),
                            "news_headlines": news_headlines,
                            "news_keywords": news_keywords,
                            "news_count": news_count,
                            "atr_pct": round(atr_pct, 5),
                            "volatility": round(volatility, 5),
                            "ensemble_probability": round(prob, 3),
                            "evolved_score": round(evolved_score, 4),
                            "evolved_decision": evolved_label,
                        }
                    )
            except Exception as exc:
                errors.append(f"{ticker}: {exc}")
        return pd.DataFrame(rows), prices, errors

    def cached_portfolio_inputs() -> tuple[pd.DataFrame, dict[str, float]]:
        full_universe = portfolio_full_universe_symbols()
        cache = fresh_scan_cache(float(optional_input("scan_cache_hours", 48)), full_universe)
        if cache.empty:
            return pd.DataFrame(), {}
        screen = read_full_market_screen()
        screen_lookup = pd.DataFrame()
        if not screen.empty:
            allowed = set(full_universe)
            screen_lookup = screen[
                screen["symbol"].astype(str).str.upper().isin(allowed)
                & screen["quote_available"].fillna(False).astype(bool)
                & pd.to_numeric(screen["price"], errors="coerce").gt(0)
            ].copy()
            active_symbols = set(screen_lookup["symbol"].astype(str).str.upper())
            cache = cache[cache["symbol"].astype(str).str.upper().isin(active_symbols)].copy()
        screen_prices = {
            str(row.symbol).upper(): float(row.price)
            for row in screen_lookup.dropna(subset=["price"]).itertuples(index=False)
            if float(row.price) > 0
        }
        cached_prices = {
            str(row.symbol).upper(): float(row.latest_price)
            for row in cache.dropna(subset=["latest_price"]).itertuples(index=False)
            if float(row.latest_price) > 0
        }
        prices = {**cached_prices, **screen_prices}
        if not screen_lookup.empty:
            screen_fields = screen_lookup[
                [
                    "symbol",
                    "fast_screen_score",
                    "fast_direction",
                    "net_percent_change",
                    "dollar_volume",
                    "is_shortable",
                    "quote_time",
                ]
            ].rename(columns={"net_percent_change": "screen_net_percent_change"})
            cache = cache.merge(screen_fields, on="symbol", how="left")
        opportunity_columns = [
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
            "atr_pct",
            "volatility",
            "news_headlines",
            "news_keywords",
            "news_count",
            "composite_news_score",
            "news_analysis_mode",
            "llm_news_direction",
            "llm_news_relevance",
            "llm_news_novelty",
            "llm_event_risk",
            "llm_news_confidence",
            "llm_news_horizon",
            "llm_news_summary",
        ]
        extra_columns = [
            "fast_screen_score",
            "fast_direction",
            "screen_net_percent_change",
            "dollar_volume",
            "is_shortable",
            "quote_time",
        ]
        columns = [column for column in opportunity_columns + extra_columns if column in cache.columns]
        return cache[columns].sort_values("score", ascending=False).reset_index(drop=True), prices

    def launch_background_scan(reason: str) -> None:
        if not is_admin():
            return
        process = background_scan_process.get("process")
        if process is not None and process.poll() is None:
            background_scan_busy.set(True)
            background_scan_message.set("A market scan batch is already running in the background.")
            return
        batch_size = max(2, min(100, int(input.background_scan_batch_size() or 12)))
        pinned = [symbol()]
        for input_id in ("custom_symbols", "portfolio_custom_symbols"):
            try:
                values = getattr(input, input_id)()
            except Exception:
                values = []
            parsed, _ = parse_symbol_list(values, max_symbols=100) if values else ([], [])
            pinned.extend(parsed)
        for frame in (read_portfolio_trades(), read_manual_trades()):
            if frame.empty or "symbol" not in frame.columns:
                continue
            if "status" in frame.columns:
                frame = frame[frame["status"].fillna("").astype(str).str.upper().eq("OPEN")]
            pinned.extend(frame["symbol"].dropna().astype(str).str.upper().tolist())
        pinned = list(dict.fromkeys(ticker for ticker in pinned if ticker))[:100]
        creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0
        process = subprocess.Popen(
            [
                sys.executable,
                "scripts/market_scan_worker.py",
                "--batch-size",
                str(batch_size),
                "--pinned-symbols",
                ",".join(pinned),
            ],
            cwd=str(Path(__file__).resolve().parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        background_scan_process["process"] = process
        background_scan_busy.set(True)
        background_scan_message.set(f"{reason}: worker process started for the next {batch_size} symbols. The app remains interactive.")

    @reactive.Effect
    def _monitor_background_scan_process():
        reactive.invalidate_later(2)
        process = background_scan_process.get("process")
        if process is None or process.poll() is None:
            return
        state = read_scan_state()
        background_scan_process["process"] = None
        background_scan_busy.set(False)
        background_scan_message.set(str(state.get("last_message") or f"Market scan worker exited with code {process.returncode}."))
        try:
            latest_opportunities, _ = cached_portfolio_inputs()
            home_opportunities_frame.set(latest_opportunities)
        except Exception:
            pass
        background_scan_tick.set(background_scan_tick.get() + 1)

    @reactive.Effect
    def _background_market_scanner():
        if not account or not account.is_admin:
            return
        reactive.invalidate_later(5)
        if not background_scan_initialized["value"]:
            background_scan_initialized["value"] = True
            return
        if not bool(input.background_scan_enabled()) or background_scan_busy.get():
            return
        if time.monotonic() < background_scan_next_due["ts"]:
            return
        interval = max(20, int(input.background_scan_interval() or 60))
        background_scan_next_due["ts"] = time.monotonic() + interval
        launch_background_scan("Scheduled all-market batch")

    @reactive.Effect
    @reactive.event(input.run_market_scan_batch)
    def _run_market_scan_batch_now():
        launch_background_scan("Manual market batch")

    def collect_watchlist_agent_rows():
        return collect_agent_rows_for_symbols(watchlist_symbols())

    def collect_portfolio_agent_rows():
        return collect_agent_rows_for_symbols(portfolio_scan_symbols())

    def enrich_with_deep_news(opportunities: pd.DataFrame) -> pd.DataFrame:
        if opportunities.empty:
            news_intelligence_message.set("News intelligence found no candidates to analyze.")
            return opportunities
        llm_signals, status = analyze_news_features_with_gpt(
            opportunities.sort_values("score", ascending=False).head(16),
            max_candidates=16,
        )
        news_intelligence_message.set(status)
        return merge_llm_news_signals(opportunities, llm_signals)

    def invalidate_client_recommendation(message: str) -> None:
        client_recommendation_frame.set(pd.DataFrame())
        client_allocation_frame.set(pd.DataFrame())
        strategy_learning_frame.set(pd.DataFrame())
        client_recommendation_signature.set("")
        client_recommendation_message.set(message)
        client_paper_plan_id.set("")
        client_paper_plan_status.set("")

    def current_client_profile_signature() -> str:
        budget = round(float(input.client_budget() or 0.0), 2)
        risk = str(input.client_risk_profile() or "MEDIUM").upper()
        holdings = re.sub(r"\s+", "", str(input.client_holdings() or "")).upper()
        return f"{budget:.2f}|{risk}|{holdings}"

    def build_current_ai_intelligence(source_label: str) -> None:
        launch_background_scan(source_label)
        opportunities, _ = cached_portfolio_inputs()
        home_opportunities_frame.set(opportunities)
        full_count = len(portfolio_full_universe_symbols())
        screen_info = full_market_screen_status(full_count, 300)
        watchlist_agents_message.set(
            f"{source_label}: loaded {len(opportunities)} fresh deep candidates from a complete market screen of "
            f"{int(screen_info.get('row_count', 0) or 0):,}/{full_count:,} symbols."
        )

    def build_and_apply_full_ai_portfolio(action_label: str) -> None:
        click_no = portfolio_click_count.get() + 1
        portfolio_click_count.set(click_no)
        launch_background_scan("Build-triggered market batch")
        agent_rows = watchlist_agents_frame.get()
        opportunities, prices = cached_portfolio_inputs()
        home_opportunities_frame.set(opportunities)
        opportunities = enrich_with_deep_news(opportunities)
        cfg = portfolio_config()
        plan = build_profile_portfolio_plans(opportunities, prices, cfg)
        watchlist_agents_frame.set(agent_rows)
        portfolio_opportunities_frame.set(opportunities)
        portfolio_plan_frame.set(plan)
        portfolio_prices.set(prices)
        invalidate_client_recommendation(
            "The six AI portfolios were rebuilt. Generate customer ideas again so the order plan uses the new allocations."
        )
        background_scan_tick.set(background_scan_tick.get() + 1)
        full_count = len(portfolio_full_universe_symbols())
        screen_info = full_market_screen_status(full_count, 300)
        if int(screen_info.get("row_count", 0) or 0) < full_count:
            portfolio_manager_message.set(
                f"{action_label} click #{click_no}: the complete Schwab market screen is being prepared in the background "
                f"({int(screen_info.get('row_count', 0) or 0):,}/{full_count:,} symbols currently available). "
                "No partial-universe portfolio was opened. Build again after the scanner finishes."
            )
            portfolio_trade_tick.set(portfolio_trade_tick.get() + 1)
            return
        session_info = market_session_status()
        if session_info["state"] != "Regular open":
            portfolio_manager_message.set(
                f"{action_label} click #{click_no}: screened all {full_count:,} listed symbols, refreshed analysis across "
                f"{len(opportunities)} dynamic deep candidates, and produced "
                f"{len(plan)} allocation targets. No simulated positions were opened or rebalanced because the regular session is closed. "
                "Pre-market and after-hours prices and news remain analysis signals for the next regular-session build."
            )
            portfolio_trade_tick.set(portfolio_trade_tick.get() + 1)
            return
        if not plan.empty and "symbol" in plan.columns:
            requested_symbols = plan["symbol"].dropna().astype(str).unique().tolist()
            realtime_prices = MARKET_DATA_HUB.wait_for_live(requested_symbols, timeout=3.0)
            if realtime_prices:
                prices = realtime_prices
                plan = build_profile_portfolio_plans(opportunities, prices, cfg)
            else:
                prices = {}
                plan = pd.DataFrame()
        if plan.empty or not prices:
            detail = "No actionable full AI allocation."
            portfolio_manager_message.set(f"{action_label} click #{click_no}: ranked {len(opportunities)} fresh cached symbols, but no positions opened. The next all-market batch is running in the background. {detail}")
            portfolio_trade_tick.set(portfolio_trade_tick.get() + 1)
            return
        if "build" in action_label.lower():
            portfolio_live_tracking_active.set(True)
            portfolio_pnl_history.clear()
            portfolio_run_started.set(datetime.now().isoformat(timespec="seconds"))
            trades, events = start_new_portfolio_run(plan, prices)
            profile_ids = plan["portfolio"].dropna().astype(str).unique().tolist()
            reset_margin_accounts(profile_ids, ai_margin_config())
        else:
            trades, events = apply_portfolio_plan(plan, prices)
        visible_trades = user_visible_ai_trades(trades)
        REALTIME_PNL_TRACKER.replace_ai_positions(visible_trades, reset_history="build" in action_label.lower())
        if "build" in action_label.lower() and not visible_trades.empty and "portfolio" in visible_trades.columns:
            for portfolio_name in visible_trades["portfolio"].dropna().astype(str).unique():
                append_pnl_history(f"card-portfolio-{portfolio_name}", 0.0)
                append_pnl_history(f"chart-portfolio-{portfolio_name}", 0.0)
            if "trade_id" in visible_trades.columns:
                for trade_id in visible_trades["trade_id"].dropna().astype(str):
                    append_pnl_history(trade_id, 0.0)
        open_count = int((visible_trades["status"].eq("OPEN")).sum()) if not visible_trades.empty and "status" in visible_trades.columns else 0
        portfolio_trade_tick.set(portfolio_trade_tick.get() + 1)
        portfolio_manager_message.set(
            f"{action_label} click #{click_no}: screened all {full_count:,} listed symbols and ranked {len(opportunities)} dynamic deep candidates built from news, K-lines, technical indicators, ML ensemble, and evolution votes; started a fresh run with {len(plan)} allocation targets, {open_count} visible AI paper positions, and {len(events)} trade events at {datetime.now().strftime('%H:%M:%S')}. The next market batch continues in the background. Initial P&L is zero by construction; tracking started at {portfolio_run_started.get() or 'current session'}."
        )

    def popular_price_cards():
        symbols = ["TSLA", "NVDA", "AAPL", "MSFT", "SPY", "QQQ"]
        zh = input.language() == "zh"
        cards = []
        for ticker in symbols:
            try:
                market = load_market_data(ticker, 30, "daily")
                data = market.data.dropna().tail(2)
                snapshot = MARKET_DATA_HUB.snapshot(ticker)
                last = float(snapshot.price) if snapshot else float(data["Close"].iloc[-1])
                prev = float(data["Close"].iloc[-2]) if len(data) > 1 else last
                change = (last / prev - 1) if prev else 0.0
                change_class = "pos" if change >= 0 else "neg"
                feed_state = snapshot.state() if snapshot else "STALE"
                age = snapshot.age_seconds() if snapshot else None
                state_text = ("实时" if feed_state == "LIVE" else "过期") if zh else feed_state
                age_text = (f"{age:.1f} 秒" if zh else f"{age:.1f}s") if age is not None else "--"
                source_text = snapshot.source if snapshot else market.source
                if zh:
                    source_text = zh_market_source(source_text)
                cards.append(
                    ui.div(
                        ui.div(ticker, class_="sym"),
                        ui.div(f"${last:,.2f}", class_="px"),
                        ui.div(f"{change:+.2%}", class_=f"chg {change_class}"),
                        ui.div(
                            ui.span(state_text, class_=f"feed-badge {feed_state.lower()}"),
                            ui.span(f"{age_text} · {source_text}", class_="news-meta"),
                            style="display:flex; align-items:center; gap:7px; margin-top:6px;",
                        ),
                        class_="price-tile",
                    )
                )
            except Exception:
                cards.append(
                    ui.div(
                        ui.div(ticker, class_="sym"),
                        ui.div("不可用" if zh else "Unavailable", class_="px"),
                        ui.div("数据源暂不可用" if zh else "source unavailable", class_="chg"),
                        class_="price-tile",
                    )
                )
        return ui.div(*cards, class_="price-strip")

    @reactive.Effect
    @reactive.event(input.refresh_home_intelligence)
    def _refresh_home_intelligence():
        initial_data_requested["value"] = True
        build_current_ai_intelligence("AI intelligence refresh")

    @reactive.Effect
    @reactive.event(input.refresh_chart)
    def _refresh_chart():
        initial_data_requested["value"] = True
        fetch_stooq.cache_clear()
        clear_market_data_cache()
        selected = chart_symbol()
        if selected and selected != symbol():
            ui.update_selectize("symbol", selected=selected, session=session)
        ui.update_text(
            "tradingview_symbol",
            value=tradingview_exchange_symbol(selected),
            session=session,
        )
        refresh_tick.set(refresh_tick.get() + 1)

    @reactive.Effect
    @reactive.event(input.scan_watchlist_agents)
    def _scan_watchlist_agents():
        if not is_admin():
            frame, _ = cached_portfolio_inputs()
            if not frame.empty:
                frame = frame[frame["symbol"].isin(watchlist_symbols())].copy()
                frame["action"] = frame["selected_side"]
                frame["agent"] = frame.get("best_agent", "AI strategy")
                frame["confidence"] = frame["score"]
                frame["reason"] = frame.get("rationale", "")
            watchlist_agents_frame.set(frame)
            watchlist_agents_message.set(
                f"已加载 {len(frame)} 个缓存信号。" if input.language() == "zh"
                else f"Loaded {len(frame)} cached signals."
            )
            return
        frame, _, errors = collect_watchlist_agent_rows()
        watchlist_agents_frame.set(frame)
        if errors:
            watchlist_agents_message.set(f"Scan complete with {len(errors)} errors: " + "; ".join(errors[:3]))
        else:
            watchlist_agents_message.set(f"Scan complete for {len(watchlist_symbols())} symbols.")

    @render.text
    def watchlist_agents_status():
        if not on_main_nav("Watchlist Monitor"):
            return ""
        message = watchlist_agents_message.get()
        if input.language() != "zh":
            return message
        if message == "Market universe scan is ready.":
            return "AI 信号扫描已就绪。"
        match = re.search(r"Scan complete for (\d+) symbols", message)
        if match:
            return f"扫描完成，共分析 {match.group(1)} 只股票。"
        match = re.search(r"Scan complete with (\d+) errors", message)
        if match:
            return f"扫描已完成，但有 {match.group(1)} 只股票的数据加载失败。"
        return message

    @render.ui
    def watchlist_agents_table():
        if not on_main_nav("Watchlist Monitor"):
            return ui.div()
        frame = watchlist_agents_frame.get()
        if frame.empty:
            if input.language() == "zh":
                title = "尚未生成 AI 信号"
                detail = "点击“扫描自选范围”后，这里会按股票展示策略方向、置信度和判断依据。"
            else:
                title = "No AI signals yet"
                detail = "Run Scan watchlist to display strategy direction, confidence, and reasoning by symbol."
            return ui.div(ui.div(title, class_="empty-title"), ui.div(detail), class_="empty-state")

        zh = input.language() == "zh"
        cards = []
        display_frame = frame.copy()
        if "confidence" in display_frame.columns:
            display_frame["confidence"] = pd.to_numeric(display_frame["confidence"], errors="coerce").fillna(0.0)
            display_frame = display_frame.sort_values(["symbol", "confidence"], ascending=[True, False])
        for row in display_frame.head(60).itertuples(index=False):
            action = str(getattr(row, "action", "Hold / No trade"))
            action_upper = action.upper()
            if "SHORT" in action_upper or "SELL" in action_upper:
                badge_class = "badge short"
            elif "HOLD" in action_upper or "FLAT" in action_upper or "NO TRADE" in action_upper:
                badge_class = "badge neutral"
            else:
                badge_class = "badge"
            confidence = float(getattr(row, "confidence", 0.0) or 0.0)
            probability = float(getattr(row, "ensemble_probability", 0.0) or 0.0)
            target = float(getattr(row, "target_position", 0.0) or 0.0)
            target_text = f"{target:+.0%}" if abs(target) <= 1.5 else f"{target:+.2f}"
            reason = str(getattr(row, "reason", ""))
            cards.append(
                ui.div(
                    ui.div(
                        ui.div(
                            ui.div(str(getattr(row, "symbol", "")), class_="symbol"),
                            ui.div(
                                zh_agent(str(getattr(row, "agent", "AI strategy")))
                                if zh and str(getattr(row, "agent", "AI strategy")) != "AI strategy"
                                else "AI 策略"
                                if zh
                                else str(getattr(row, "agent", "AI strategy")),
                                class_="agent",
                            ),
                        ),
                        ui.span(zh_action(action) if zh else action, class_=badge_class),
                        class_="head",
                    ),
                    ui.div(
                        ui.div(ui.div("目标仓位" if zh else "Target", class_="k"), ui.div(target_text, class_="v"), class_="stat"),
                        ui.div(ui.div("置信度" if zh else "Confidence", class_="k"), ui.div(f"{confidence:.0%}", class_="v"), class_="stat"),
                        ui.div(ui.div("模型上涨概率" if zh else "Model upside", class_="k"), ui.div(f"{probability:.0%}", class_="v"), class_="stat"),
                        class_="stats",
                    ),
                    ui.div(zh_reason(reason) if zh else reason, class_="reason"),
                    class_="agent-monitor-card",
                )
            )
        return ui.div(*cards, class_="agent-monitor-grid")

    @reactive.Calc
    def notable_data_frame():
        news_frame, _ = watchlist_news_data()
        return build_notable_data_rows(watchlist_agents_frame.get(), news_frame)

    @render.ui
    def home_hot_news_table():
        frame, status_note = home_hot_news_data()
        if frame.empty:
            if input.language() == "zh":
                message = "暂未返回实时股票新闻。"
                if status_note:
                    message += f" 状态：{status_note}"
            else:
                message = "No live stock news returned yet."
                if status_note:
                    message += f" Status: {status_note}"
            return ui.div(message, class_="muted")
        zh = input.language() == "zh"
        items = []
        for row in frame.head(4).itertuples():
            title = str(getattr(row, "title", "Untitled news"))
            link = str(getattr(row, "link", "") or "#")
            symbol_text = str(getattr(row, "symbol", ""))
            source_text = str(getattr(row, "source", ""))
            provider_text = str(getattr(row, "provider", ""))
            score = getattr(row, "aggregate_symbol_score", "")
            items.append(
                ui.div(
                    ui.tags.a(title, href=link, target="_blank"),
                    ui.div(f"{symbol_text} | {source_text} | {provider_text}", class_="news-meta"),
                    ui.div(
                        f"AI 关注原因：该新闻可能影响市场情绪、波动率或短期仓位。综合新闻分数：{score}。"
                        if zh
                        else f"Why it matters: this headline may affect sentiment, volatility, or short-term positioning. Aggregate news score: {score}.",
                        class_="news-explain",
                    ),
                    class_="news-item",
                )
            )
        return ui.div(*items, class_="news-feed")

    @render.ui
    def home_market_header():
        reactive.invalidate_later(1)
        zh = input.language() == "zh"
        selected_symbol = chart_symbol()
        snapshot = MARKET_DATA_HUB.snapshot(selected_symbol)
        if snapshot is not None:
            reference_close = snapshot.official_close
            if reference_close is None:
                reference_close, _ = MARKET_DATA_HUB.reference_close(selected_symbol)
            last = float(snapshot.price)
            change = last / reference_close - 1 if reference_close else 0.0
            change_class = "pos" if change >= 0 else "neg"
            state_text = "实时" if snapshot.state() == "LIVE" else "最新可用快照"
            if not zh:
                state_text = "Live" if snapshot.state() == "LIVE" else "Latest available snapshot"
            source_text = zh_market_source(snapshot.source) if zh else snapshot.source
            return ui.div(
                ui.div(selected_symbol, class_="big-symbol"),
                ui.div(f"${last:,.2f}", class_="big-price"),
                ui.div(f"{change:+.2%}", class_=f"chg {change_class}"),
                ui.div(
                    f"{state_text} · " + (("数据源：" if zh else "Source: ") + source_text),
                    class_="data-source",
                ),
            )

        result = market_data()
        df = result.data.dropna(subset=["Close"])
        if len(df) < 2:
            return ui.div(
                ui.div(selected_symbol, class_="big-symbol"),
                ui.div("正在连接 Schwab 行情" if zh else "Connecting to Schwab market data", class_="muted"),
                ui.div("等待首个共享行情快照" if zh else "Waiting for the first shared quote snapshot", class_="data-source"),
            )
        last = float(df["Close"].iloc[-1])
        prev = float(df["Close"].iloc[-2])
        change = last / prev - 1 if prev else 0.0
        change_class = "pos" if change >= 0 else "neg"
        return ui.div(
            ui.div(selected_symbol, class_="big-symbol"),
            ui.div(f"${last:,.2f}", class_="big-price"),
            ui.div(f"{change:+.2%}", class_=f"chg {change_class}"),
            ui.div(("数据源：" if zh else "Source: ") + (zh_market_source(result.source) if zh else result.source), class_="data-source"),
        )

    @render.ui
    def home_market_summary_chart():
        cache_key = refresh_tick.get()
        return tradingview_iframe(
            tradingview_exchange_symbol(chart_symbol()),
            height=510,
            locale="zh_CN" if input.language() == "zh" else "en",
            cache_key=cache_key,
        )

    @render.ui
    def home_watchlist_rail():
        rows = []
        for ticker in watchlist_symbols()[:10]:
            try:
                market = load_market_data(ticker, 30, "daily")
                data = market.data.dropna().tail(2)
                last = float(data["Close"].iloc[-1])
                prev = float(data["Close"].iloc[-2]) if len(data) > 1 else last
                change = last / prev - 1 if prev else 0.0
                change_class = "pos" if change >= 0 else "neg"
                rows.append(
                    ui.div(
                        ui.div(ticker, class_="sym"),
                        ui.div(f"{last:,.2f}", class_="last"),
                        ui.div(f"{change:+.2%}", class_=f"chg {change_class}"),
                        class_="watch-row",
                    )
                )
            except Exception:
                rows.append(
                    ui.div(
                        ui.div(ticker, class_="sym"),
                        ui.div("--", class_="last"),
                        ui.div("不可用" if input.language() == "zh" else "unavailable", class_="chg"),
                        class_="watch-row",
                    )
                )
        return ui.div(*rows)

    @render.ui
    def full_news_feed():
        if not on_main_nav("News Center"):
            return ui.div()
        frame, status_note = watchlist_news_data()
        if frame.empty:
            return ui.div(
                ui.div("暂未返回实时股票新闻" if input.language() == "zh" else "No live stock news returned yet", class_="empty-title"),
                ui.div("系统已尝试正式新闻 API 和 RSS 备用源；详细状态请查看开发者页面。" if input.language() == "zh" else "The app checked configured news APIs and RSS fallbacks. See Admin / Developer for provider details."),
                class_="empty-state",
            )
        zh = input.language() == "zh"
        items = []
        for row in frame.head(40).itertuples():
            title = str(getattr(row, "title", "Untitled news"))
            link = str(getattr(row, "link", "") or "#")
            symbol_text = str(getattr(row, "symbol", ""))
            source_text = str(getattr(row, "source", ""))
            provider_text = str(getattr(row, "provider", ""))
            published = str(getattr(row, "published", ""))
            score = getattr(row, "aggregate_symbol_score", "")
            items.append(
                ui.div(
                    ui.tags.a(title, href=link, target="_blank"),
                    ui.div(f"{symbol_text} | {source_text} | {provider_text} | {published}", class_="news-meta"),
                    ui.div(
                        f"AI 背景：该新闻可能影响市场情绪、市场环境、波动率或组合敞口。股票综合分数：{score}。"
                        if zh
                        else f"AI context: this item is monitored because it may affect sentiment, market regime, volatility, or portfolio exposure. Aggregate symbol score: {score}.",
                        class_="news-explain",
                    ),
                    class_="news-item",
                )
            )
        return ui.div(*items, class_="news-feed")

    @render.ui
    def popular_price_strip():
        reactive.invalidate_later(0.5)
        refresh_tick.get()
        return popular_price_cards()

    @render.ui
    def popular_price_strip_news():
        if not on_main_nav("News Center"):
            return ui.div()
        reactive.invalidate_later(0.5)
        refresh_tick.get()
        return popular_price_cards()

    @render.ui
    def home_notable_data_table():
        frame = notable_data_frame()
        if frame.empty or "message" in frame.columns:
            return ui.div("运行 AI 扫描后将在这里显示重要数据。" if input.language() == "zh" else "Run AI scan to populate notable data.", class_="muted")
        zh = input.language() == "zh"
        cards = []
        for row in frame.head(6).itertuples():
            alert_level = str(getattr(row, "alert_level", "Normal"))
            evolved_decision = str(getattr(row, "evolved_decision", ""))
            cards.append(
                ui.div(
                    ui.div(str(getattr(row, "symbol", "")), class_="k"),
                    ui.div(zh_alert_level(alert_level) if zh else alert_level, class_="v"),
                    ui.div(
                        (
                            f"偏向 {getattr(row, 'net_agent_bias', 0)} | 置信度 {getattr(row, 'avg_confidence', 0)} | 新闻分数 {getattr(row, 'news_score', 0)}"
                            if zh
                            else f"Bias {getattr(row, 'net_agent_bias', 0)} | confidence {getattr(row, 'avg_confidence', 0)} | news {getattr(row, 'news_score', 0)}"
                        ),
                        class_="n",
                    ),
                    ui.div(zh_action(evolved_decision) if zh else evolved_decision, class_="news-meta"),
                    class_="signal-card",
                )
            )
        return ui.div(*cards, class_="signal-grid")

    @render.data_frame
    def alerts_indicator_table():
        if not on_main_nav("Alerts"):
            return localized_data_grid(pd.DataFrame())
        return localized_data_grid(notable_data_frame(), filters=True, height="320px")

    @render.ui
    def home_tradingview_widget():
        cache_key = refresh_tick.get()
        return tradingview_iframe(
            tradingview_exchange_symbol(chart_symbol()),
            height=500,
            locale="zh_CN" if input.language() == "zh" else "en",
            cache_key=cache_key,
        )

    @render.ui
    def tradingview_full_widget():
        if not on_main_nav("TradingView Charts"):
            return ui.div()
        return tradingview_iframe(
            tradingview_exchange_symbol(input.tradingview_symbol()),
            height=720,
            locale="zh_CN" if input.language() == "zh" else "en",
            cache_key=refresh_tick.get(),
        )

    @render.text
    def home_market_judgment():
        if input.language() == "zh":
            return market_judgment_cn(portfolio_opportunities_frame.get(), notable_data_frame())
        return market_judgment_from_frames(portfolio_opportunities_frame.get(), notable_data_frame())

    @reactive.Effect
    @reactive.event(input.generate_home_trade_ideas)
    def _generate_home_trade_ideas():
        if client_paper_plan_busy.get():
            return
        client_paper_plan_id.set("")
        client_paper_plan_applied.set(False)
        client_paper_plan_status.set("")
        client_recommendation_message.set("Building customer-specific ideas from news, market signals, and adaptive AI portfolio weights...")
        try:
            plan = portfolio_plan_frame.get()
            if plan.empty or "portfolio" not in plan.columns:
                cached_opportunities, cached_prices = cached_portfolio_inputs()
                if not cached_opportunities.empty and cached_prices:
                    if is_admin():
                        cached_opportunities = enrich_with_deep_news(cached_opportunities)
                    plan = build_profile_portfolio_plans(cached_opportunities, cached_prices, portfolio_config())
                    if not plan.empty:
                        portfolio_plan_frame.set(plan)
                        portfolio_opportunities_frame.set(cached_opportunities)
                        portfolio_prices.set(cached_prices)
                if plan.empty:
                    stored = user_visible_ai_trades(read_portfolio_trades())
                    restored = stored[stored["status"].fillna("").astype(str).str.upper().eq("OPEN")].copy() if not stored.empty and "status" in stored else pd.DataFrame()
                    if not restored.empty:
                        plan = restored.copy()
                        restored_prices = {
                            str(row.symbol).upper(): float(getattr(row, "current_price", getattr(row, "entry_price", 0.0)) or 0.0)
                            for row in restored.itertuples(index=False)
                        }
                        restored_opportunities = restored.sort_values("created_at").drop_duplicates("symbol", keep="last").copy()
                        restored_opportunities["selected_side"] = restored_opportunities["side"]
                        restored_opportunities["best_agent"] = restored_opportunities.get("agent", "Restored AI portfolio")
                        portfolio_plan_frame.set(plan)
                        portfolio_opportunities_frame.set(restored_opportunities)
                        portfolio_prices.set(restored_prices)
                        news_intelligence_message.set("Fresh market candidates were unavailable, so intelligence was restored from the latest active six-portfolio build.")
            if plan.empty:
                raise RuntimeError("No AI portfolio build exists yet. Build the six AI portfolios first, then generate the customer paper plan.")
            holdings = parse_holdings(input.client_holdings())
            prices = dict(portfolio_prices.get())
            if not plan.empty:
                for row in plan.itertuples(index=False):
                    ticker = str(getattr(row, "symbol", "")).upper()
                    entry_price = float(getattr(row, "entry_price", 0.0) or 0.0)
                    if ticker and entry_price > 0:
                        prices.setdefault(ticker, entry_price)
            for ticker in holdings:
                if float(prices.get(ticker, 0.0) or 0.0) > 0:
                    continue
                snapshot = MARKET_DATA_HUB.snapshot(ticker)
                if snapshot and float(snapshot.price or 0.0) > 0:
                    prices[ticker] = float(snapshot.price)
                    continue
                try:
                    market = load_market_data(ticker, 30, "daily")
                    prices[ticker] = float(market.data.dropna().tail(1)["Close"].iloc[0])
                except Exception:
                    pass
            orders, allocations, learned_weights = build_client_trade_recommendations(
                plan=plan,
                opportunities=portfolio_opportunities_frame.get(),
                portfolio_trades=user_visible_ai_trades(read_portfolio_trades()),
                prices=prices,
                budget=float(input.client_budget() or 0.0),
                holdings=holdings,
                risk_level=str(input.client_risk_profile() or "MEDIUM"),
            )
            client_recommendation_frame.set(orders)
            client_allocation_frame.set(allocations)
            strategy_learning_frame.set(learned_weights)
            client_recommendation_signature.set(current_client_profile_signature())
            client_paper_plan_id.set(uuid4().hex)
            client_paper_plan_generated_at.set(time.monotonic())
            actionable = int((orders["quantity"] > 0).sum()) if not orders.empty and "quantity" in orders else 0
            if allocations.empty:
                if actionable:
                    client_recommendation_message.set(
                        f"No new position met the {str(input.client_risk_profile() or 'MEDIUM').lower()}-risk confidence threshold. "
                        f"Generated {actionable} close or cover legs to move existing paper holdings outside the qualified target set to zero."
                    )
                else:
                    client_recommendation_message.set(
                        f"No new position met the {str(input.client_risk_profile() or 'MEDIUM').lower()}-risk confidence threshold. "
                        "The explicit recommendation is no trade and no leverage until the six-portfolio evidence improves."
                    )
            else:
                client_recommendation_message.set(
                    f"Generated {actionable} explicit paper order legs from {len(allocations)} target holdings. "
                    f"{news_intelligence_message.get()} Existing holdings were treated as portfolio quantities; blank means zero."
                )
        except Exception as exc:
            client_recommendation_frame.set(pd.DataFrame())
            client_allocation_frame.set(pd.DataFrame())
            client_recommendation_signature.set("")
            client_recommendation_message.set(f"Customer-specific recommendation could not be generated: {exc}")

    @render.ui
    def home_recommendation_summary():
        zh = input.language() == "zh"
        message = client_recommendation_message.get()
        news_message = news_intelligence_message.get()
        orders = client_recommendation_frame.get()
        allocations = client_allocation_frame.get()
        learned = strategy_learning_frame.get()
        generated_signature = client_recommendation_signature.get()
        if generated_signature and generated_signature != current_client_profile_signature():
            shown = (
                "预算、持仓或风险偏好已经变化。请重新点击“生成想法”，系统会重新计算数量、杠杆、止损和止盈。"
                if zh
                else "Customer inputs changed. Generate ideas again to recalculate quantities, leverage, stops, and targets."
            )
            return ui.div(shown, class_="client-plan-summary")
        if orders.empty:
            shown = (
                "输入投资组合总预算、可选的当前持仓和风险偏好，然后点击“生成想法”。持仓格式示例：AAPL:10, TSLA:-3；负数表示空头。"
                if zh
                else "Enter total portfolio budget, optional current holdings, and risk preference, then click Generate ideas. Example: AAPL:10, TSLA:-3; negative quantities are short."
            )
            lowered = str(message).lower()
            if "no new position met" in lowered:
                shown = (
                    "当前没有股票通过所选风险等级的置信度门槛。明确建议是暂不开新仓、不使用杠杆，等待六个 AI 组合形成更强的一致证据。"
                    if zh
                    else message
                )
            elif "changed" in lowered or "rebuilt" in lowered:
                shown = (
                    "预算、持仓、风险偏好或六个 AI 组合结果已经变化。请重新点击“生成想法”，系统会重新计算数量、杠杆、止损和止盈。"
                    if zh
                    else message
                )
            elif "could not" in lowered:
                shown = zh_dynamic_message(message) if zh else message
            return ui.div(shown, class_="client-plan-summary")
        if allocations.empty:
            shown = (
                "当前没有新标的通过风险门槛。系统已把不在合格目标集合中的现有模拟持仓列为平仓或回补指令；执行后目标敞口为零。"
                if zh
                else message
            )
            return ui.div(shown, class_="client-plan-summary")
        leverage = float(pd.to_numeric(orders.get("recommended_leverage", pd.Series([1.0])), errors="coerce").fillna(1.0).max())
        gross = float(pd.to_numeric(orders.get("gross_exposure", pd.Series([0.0])), errors="coerce").fillna(0.0).max())
        learned_count = int((learned["closed_trades"] > 0).sum()) if not learned.empty and "closed_trades" in learned else 0
        if zh:
            news_label = "LLM 与关键词 NLP" if "LLM +" in news_message else "关键词 NLP 备用模式"
            shown = (
                f"已生成客户专属模拟方案：目标总敞口 {gross:.2f} 倍，建议杠杆 {leverage:.2f} 倍。"
                f"{learned_count} 个策略已有已平仓学习样本；新闻：{news_label}。"
            )
        else:
            shown = (
                f"Target exposure {gross:.2f}x · Leverage {leverage:.2f}x · "
                f"{learned_count} strategies with closed-trade evidence · "
                f"News: {'LLM + NLP' if 'LLM +' in news_message else 'NLP fallback'}."
            )
        if "restored from" in news_message.lower():
            shown += " 使用历史 AI 组合快照，非当前全市场结果。" if zh else " Historical portfolio snapshot; not a fresh market scan."
        return ui.div(shown, class_="client-plan-summary")

    @output(suspend_when_hidden=False)
    @render.ui
    def home_apply_paper_plan_button():
        orders = client_recommendation_frame.get()
        if orders.empty or not client_paper_plan_id.get():
            return ui.div()
        actionable = pd.to_numeric(orders.get("quantity", pd.Series(dtype=float)), errors="coerce").fillna(0).gt(0).any()
        if not actionable:
            return ui.div()
        if not current_account():
            zh = input.language() == "zh"
            lang = "zh" if zh else "en"
            return ui.tags.a(
                "登录后应用方案" if zh else "Sign in to apply",
                href=f"/account/login?lang={lang}",
                class_="btn btn-primary",
            )
        applied = client_paper_plan_applied.get()
        busy = client_paper_plan_busy.get()
        outdated = client_recommendation_signature.get() != current_client_profile_signature()
        zh = input.language() == "zh"
        label = ("已应用到模拟账户" if zh else "Applied to paper account") if applied else ("正在核验行情…" if zh else "Checking quotes...") if busy else ("应用到模拟账户" if zh else "Apply to paper account")
        return ui.input_action_button(
            "apply_home_paper_plan", label, class_="btn-primary",
            disabled=applied or busy or outdated,
        )

    @output(suspend_when_hidden=False)
    @render.ui
    def home_apply_paper_plan_status():
        message = client_paper_plan_status.get()
        if isinstance(message, tuple):
            message = message[1] if input.language() == "zh" else message[0]
        return ui.div(message, class_="paper-apply-status", role="status") if message else ui.div()

    @reactive.Effect
    @reactive.event(input.apply_home_paper_plan)
    async def _apply_home_paper_plan():
        zh = input.language() == "zh"

        def feedback(en: str, cn: str, success: bool = False) -> None:
            client_paper_plan_status.set((en, cn))
            title = ("应用成功" if success else "未执行模拟分配") if zh else ("Paper plan applied" if success else "Paper allocation not executed")
            ui.modal_show(ui.modal(
                cn if zh else en,
                title=title,
                footer=ui.modal_button("关闭" if zh else "Close", class_="btn-primary"),
                easy_close=True,
                class_="paper-plan-feedback",
            ), session=session)

        if client_paper_plan_busy.get():
            ui.notification_show("正在核验最新报价，请稍候。" if zh else "Validating the latest quotes. Please wait.", duration=4, session=session)
            return
        if client_paper_plan_applied.get():
            feedback("This plan is already saved in your manual paper account; it was not applied again.", "此方案已写入用户模拟账户，没有重复执行。", success=True)
            return
        orders = client_recommendation_frame.get().copy()
        plan_id = client_paper_plan_id.get()
        signature = client_recommendation_signature.get()

        def blocked(en: str, cn: str) -> None:
            feedback(en, cn)

        if not current_account():
            blocked("Sign in to apply ideas to your paper account.", "请登录后将方案应用到你的模拟账户。")
            return
        if not plan_id or signature != current_client_profile_signature():
            blocked("Customer inputs changed. Generate ideas again.", "客户设置已变化，请重新生成想法。")
            return
        if time.monotonic() - client_paper_plan_generated_at.get() > 300:
            blocked("This plan is older than 5 minutes. Generate ideas again.", "方案已超过 5 分钟，请重新生成后再应用。")
            return
        if market_session_status()["state"] != "Regular open":
            blocked("Paper allocation is available only during regular market hours. No positions were changed.", "当前不是美股正常交易时段，未调整模拟持仓。请在开盘后应用方案。")
            return
        expected = parse_holdings(input.client_holdings())
        if manual_paper_holdings(read_owned_manual_trades()) != expected:
            blocked("Current holdings must match your manual paper account. Update holdings and generate ideas again.", "填写的当前持仓与用户模拟账户不一致，请按模拟账户持仓重新生成方案。")
            return
        client_paper_plan_busy.set(True)
        committed_count = 0
        try:
            symbols = sorted(set(orders.loc[orders["quantity"].gt(0), "symbol"].astype(str)) | set(expected))
            prices = await asyncio.to_thread(schwab_realtime_quotes, symbols, 3.0)
            if not current_account():
                blocked("Your session ended. Sign in again to apply the plan.", "登录已失效，请重新登录后应用方案。")
                return
            if signature != current_client_profile_signature() or plan_id != client_paper_plan_id.get():
                blocked("The plan changed during quote validation. Generate ideas again.", "核验行情期间方案发生变化，请重新生成。")
                return
            if market_session_status()["state"] != "Regular open":
                blocked("The regular session ended. No positions were changed.", "美股正常交易时段已结束，未调整模拟持仓。")
                return
            if any(symbol not in prices for symbol in symbols):
                blocked("Fresh Schwab quotes are unavailable. Reauthorize Schwab if needed; no paper orders were filled.", "无法取得全部股票的 Schwab 实时报价，请检查或重新授权 Schwab；没有成交任何模拟订单。")
                return
            leverage = float(pd.to_numeric(orders["recommended_leverage"], errors="coerce").max())
            with manual_storage():
                stored = read_manual_trades()
                existing_config = manual_margin_config()
                accounts = read_margin_accounts()
                account_rows = accounts[accounts["account_id"].eq("Manual Paper Account")] if not accounts.empty else accounts
                starting_equity = float(account_rows.iloc[-1]["starting_equity"]) if not stored.empty and not account_rows.empty else existing_config.starting_equity
                config = margin_config_from_inputs(
                    float(input.client_budget()) if stored.empty else starting_equity,
                    "REG_T" if stored.empty else existing_config.account_type,
                    leverage,
                )
                updated, count = apply_recommended_paper_plan(orders, prices, config, plan_id, expected)
            committed_count = count
            client_paper_plan_applied.set(True)
            manual_live_tracking_active.set(True)
            update_manual_position_tracker(updated, reset_history=stored.empty)
            manual_trade_tick.set(manual_trade_tick.get() + 1)
            margin_tick.set(margin_tick.get() + 1)
            ui.update_numeric("manual_starting_equity", value=config.starting_equity, session=session)
            ui.update_select("manual_margin_type", selected=config.account_type, session=session)
            ui.update_numeric("manual_max_leverage", value=config.max_leverage, session=session)
            message = f"已应用 {count} 条 AI 模拟订单。仅调整本地用户模拟账户，未发送到 Schwab。" if zh else f"Applied {count} AI paper order legs to your manual paper account. No Schwab orders were sent."
            manual_trade_message.set(message)
            ui.update_navs("main_nav", selected="Manual Paper Trading", session=session)
            feedback(
                f"Applied {count} AI paper order legs to your manual paper account. No Schwab orders were sent.",
                f"已应用 {count} 条 AI 模拟订单。仅调整本地用户模拟账户，未发送到 Schwab。",
                success=True,
            )
        except ValueError as exc:
            if committed_count:
                feedback(f"{committed_count} paper order legs were saved, but the account display could not refresh. Open Manual Paper Trading to check the records; do not apply again.", f"{committed_count} 条模拟订单已保存，但账户显示刷新失败。请打开用户模拟交易查看记录，不要重复应用。", success=True)
                return
            reason = str(exc)
            if zh:
                if "2%" in reason or "bracket" in reason:
                    reason = "最新价格已偏离方案参考价或止盈止损范围，请重新生成方案。"
                elif "holdings" in reason:
                    reason = "模拟账户持仓发生变化，请填写最新持仓并重新生成。"
                elif "already" in reason:
                    reason = "此方案已经应用，不能重复执行。"
                else:
                    reason = "整批订单未通过数量、仓位或保证金校验，未写入任何模拟订单。"
            blocked(f"Paper allocation blocked: {reason}", f"模拟分配已阻止：{reason}")
        except Exception:
            if committed_count:
                feedback(f"{committed_count} paper order legs were saved, but the account display could not refresh. Open Manual Paper Trading to check the records; do not apply again.", f"{committed_count} 条模拟订单已保存，但账户显示刷新失败。请打开用户模拟交易查看记录，不要重复应用。", success=True)
            else:
                blocked("Paper allocation failed. Check the manual account before retrying.", "模拟分配失败，请检查用户模拟账户状态后再重试。")
        finally:
            client_paper_plan_busy.set(False)

    @render.ui
    def home_market_pulse():
        zh = input.language() == "zh"
        opportunities = home_opportunities_frame.get()
        notable = notable_data_frame()
        full_count = len(portfolio_full_universe_symbols())
        screen_info = full_market_screen_status(full_count, 300)
        screened_count = int(screen_info.get("row_count", 0) or 0)
        available_count = int(screen_info.get("available_count", 0) or 0)
        if opportunities.empty and notable.empty:
            return ui.div(
                ui.div("尚未生成 AI 扫描结果。" if zh else "No AI scan has been generated yet.", class_="empty-state"),
                ui.div(
                    ui.div(ui.span("上市目录" if zh else "Listed directory"), ui.strong(f"{full_count:,}"), class_="pulse-row"),
                    ui.div(ui.span("已完成筛选" if zh else "Screened"), ui.strong(f"{screened_count:,}"), class_="pulse-row"),
                    ui.div(ui.span("可用报价" if zh else "Usable quotes"), ui.strong(f"{available_count:,}"), class_="pulse-row"),
                    ui.div(ui.span("下一步" if zh else "Next step"), ui.strong("运行 AI 扫描" if zh else "Run AI scan"), class_="pulse-row"),
                    class_="pulse-stack",
                ),
            )
        long_count = int((opportunities["selected_side"] == "LONG").sum()) if not opportunities.empty and "selected_side" in opportunities else 0
        short_count = int((opportunities["selected_side"] == "SHORT").sum()) if not opportunities.empty and "selected_side" in opportunities else 0
        avg_score = float(opportunities["score"].mean()) if not opportunities.empty and "score" in opportunities else 0.0
        high_alerts = 0 if notable.empty or "alert_level" not in notable else int((notable["alert_level"] == "High").sum())
        top_symbol = "Pending" if opportunities.empty else str(opportunities.head(1)["symbol"].iloc[0])
        return ui.div(
            ui.div(
                ui.div(ui.span("上市目录" if zh else "Listed directory"), ui.strong(f"{full_count:,}"), class_="pulse-row"),
                ui.div(ui.span("已完成筛选" if zh else "Screened"), ui.strong(f"{screened_count:,}"), class_="pulse-row"),
                ui.div(ui.span("深度候选" if zh else "Deep candidates"), ui.strong(str(len(opportunities))), class_="pulse-row"),
                ui.div(ui.span("做多候选" if zh else "Long candidates"), ui.strong(str(long_count)), class_="pulse-row"),
                ui.div(ui.span("做空候选" if zh else "Short candidates"), ui.strong(str(short_count)), class_="pulse-row"),
                ui.div(ui.span("平均分数" if zh else "Average score"), ui.strong(f"{avg_score:.2f}"), class_="pulse-row"),
                ui.div(ui.span("高等级预警" if zh else "High alerts"), ui.strong(str(high_alerts)), class_="pulse-row"),
                ui.div(ui.span("最高候选" if zh else "Top candidate"), ui.strong(top_symbol), class_="pulse-row"),
                class_="pulse-stack",
            ),
            ui.div(market_judgment_cn(opportunities, notable) if zh else market_judgment_from_frames(opportunities, notable), class_="portfolio-view"),
        )

    @render.ui
    def home_trade_idea_cards():
        zh = input.language() == "zh"

        def price_label(value) -> str:
            if pd.isna(value) or float(value) <= 0:
                return "--"
            price = float(value)
            return f"${price:,.2f}" if price >= 1 else "$" + f"{price:.8f}".rstrip("0")

        ideas = client_recommendation_frame.get()
        generated_signature = client_recommendation_signature.get()
        if generated_signature and generated_signature != current_client_profile_signature():
            return ui.div(
                "客户设置已经变化，请重新生成模拟交易方案。"
                if zh
                else "Customer inputs changed. Generate the paper order plan again.",
                class_="empty-state",
            )
        if ideas.empty or "message" in ideas.columns:
            message = client_recommendation_message.get()
            lowered = str(message).lower()
            if "no new position met" in lowered:
                empty_copy = (
                    "当前没有股票通过所选风险门槛：不开新仓，也不使用杠杆。市场条件或六组合证据变化后再重新生成。"
                    if zh
                    else message
                )
            elif "changed" in lowered or "rebuilt" in lowered:
                empty_copy = (
                    "客户设置或六个 AI 组合已经变化，请重新生成模拟交易方案。"
                    if zh
                    else message
                )
            else:
                empty_copy = "点击“生成想法”，根据六个 AI 组合生成客户专属模拟订单。" if zh else "Click Generate ideas to build a customer-specific paper order plan from the six AI portfolios."
            return ui.div(
                empty_copy,
                class_="empty-state",
            )
        cards = []
        action_labels_zh = {
            "BUY_TO_OPEN": "买入并建立/增加多头",
            "SELL_TO_REDUCE": "卖出并减少多头",
            "SELL_TO_CLOSE": "卖出并平掉多头",
            "SELL_SHORT": "卖空并建立/增加空头",
            "BUY_TO_COVER": "买入并回补空头",
            "HOLD": "持有，无需调仓",
            "REVIEW_NO_FRESH_PRICE": "缺少最新价格，暂不调整",
        }
        for row in ideas.itertuples(index=False):
            action = str(getattr(row, "action", "HOLD"))
            side_class = "badge short" if action in {"SELL_SHORT", "SELL_TO_CLOSE", "SELL_TO_REDUCE"} else "badge"
            shown_action = action_labels_zh.get(action, action) if zh else action.replace("_", " ").title()
            quantity = int(getattr(row, "quantity", 0) or 0)
            current_quantity = int(getattr(row, "current_quantity", 0) or 0)
            target_quantity = int(getattr(row, "target_quantity", 0) or 0)
            stop_loss = getattr(row, "stop_loss", np.nan)
            take_profit = getattr(row, "take_profit", np.nan)
            stop_text = price_label(stop_loss)
            take_text = price_label(take_profit)
            portfolios = str(getattr(row, "supporting_portfolios", "") or "")
            portfolio_names = [name.strip() for name in portfolios.split(";") if name.strip()]
            news_mode = str(getattr(row, "news_analysis_mode", "") or "lexical NLP fallback")
            explanation = str(getattr(row, "explanation", "") or "")
            if zh:
                support_count = len(portfolio_names)
                consensus = float(getattr(row, "portfolio_consensus", 0) or 0)
                news_score = float(getattr(row, "news_score", 0) or 0)
                contextual_samples = int(getattr(row, "contextual_learning_samples", 0) or 0)
                if portfolios:
                    explanation = (
                        f"{support_count} 个 AI 组合支持这个方向；历史表现加权后的一致度为 {consensus:.0%}，"
                        f"新闻影响分为 {news_score:+.2f}。相似市场环境下已有 {contextual_samples} 条已平仓学习样本。"
                    )
                else:
                    explanation = "该持仓不在新的合格目标组合中，因此模拟方案建议把仓位降至零。"
            cards.append(
                ui.div(
                    ui.div(
                        ui.div(
                            ui.div(str(getattr(row, "symbol", "")), class_="symbol"),
                            ui.div(f"{shown_action} {quantity}" if quantity else shown_action, class_="action"),
                        ),
                        ui.div(f"{float(getattr(row, 'confidence', 0) or 0):.0%}", class_=side_class),
                        class_="top",
                    ),
                    ui.div(
                        ui.div("当前 → 目标" if zh else "Current → target", ui.tags.strong(f"{current_quantity} → {target_quantity}")),
                        ui.div("参考价格" if zh else "Reference price", ui.tags.strong(price_label(getattr(row, "reference_price", 0) or 0))),
                        ui.div("止损" if zh else "Stop loss", ui.tags.strong(stop_text)),
                        ui.div("止盈" if zh else "Take profit", ui.tags.strong(take_text)),
                        ui.div("建议杠杆" if zh else "Leverage", ui.tags.strong(f"{float(getattr(row, 'recommended_leverage', 1) or 1):.2f}x")),
                        ui.div("目标权重" if zh else "Target weight", ui.tags.strong(f"{float(getattr(row, 'target_weight', 0) or 0):.1%}")),
                        class_="meta",
                    ),
                    ui.div(
                        (
                            f"组合支持：{'、'.join(zh_portfolio_name(name) for name in portfolio_names) if portfolios else '目标退出'}"
                            if zh
                            else f"Portfolio support: {portfolios or 'allocation exit'}"
                        ),
                        class_="portfolio-proof",
                    ),
                    ui.div((f"新闻模式：{'LLM + 关键词 NLP' if 'LLM +' in news_mode else '关键词 NLP 备用模式'}" if zh else f"News mode: {news_mode}"), class_="news-meta"),
                    ui.div(zh_dynamic_message(explanation) if zh else explanation, class_="reason"),
                    class_="idea-card",
                )
            )
        return ui.div(*cards, class_="idea-grid")

    def portfolio_config() -> PortfolioConfig:
        return PortfolioConfig(
            capital=float(input.portfolio_capital()),
            max_positions=int(input.portfolio_max_positions()),
            max_position_pct=float(input.portfolio_max_weight()),
            long_short_gross_limit=float(input.portfolio_gross_limit()),
            allow_short=bool(input.portfolio_allow_short()),
            min_score=float(input.portfolio_min_score()),
            account_type=str(input.portfolio_margin_type() or "REG_T"),
            max_leverage=float(input.portfolio_max_leverage() or 2.0),
        )

    def margin_config_from_inputs(starting_equity: float, account_type: str, max_leverage: float) -> MarginConfig:
        account_type = str(account_type or "REG_T").upper()
        portfolio_margin = account_type == "PORTFOLIO_MARGIN"
        return MarginConfig(
            starting_equity=float(starting_equity),
            account_type=account_type,
            max_leverage=float(max_leverage),
            initial_long_rate=0.25 if portfolio_margin else 0.50,
            initial_short_rate=0.30 if portfolio_margin else 0.50,
            maintenance_long_rate=0.15 if portfolio_margin else 0.25,
            maintenance_short_rate=0.20 if portfolio_margin else 0.30,
        )

    def ai_margin_config() -> MarginConfig:
        return margin_config_from_inputs(
            float(input.portfolio_capital() or 100000),
            str(input.portfolio_margin_type() or "REG_T"),
            float(input.portfolio_max_leverage() or 2.0),
        )

    def manual_margin_config() -> MarginConfig:
        return margin_config_from_inputs(
            float(input.manual_starting_equity() or 100000),
            str(input.manual_margin_type() or "REG_T"),
            float(input.manual_max_leverage() or 2.0),
        )

    def apply_current_ai_plan(action_label: str) -> None:
        plan = portfolio_plan_frame.get()
        prices = portfolio_prices.get()
        if plan.empty or not prices:
            opportunities = portfolio_opportunities_frame.get()
            if not opportunities.empty and "score" in opportunities:
                max_score = float(opportunities["score"].max())
                min_score = float(input.portfolio_min_score())
                portfolio_manager_message.set(
                    f"{action_label} could not open paper positions. Best score {max_score:.2f}; minimum opportunity score {min_score:.2f}. Lower the threshold or broaden the market universe."
                )
            else:
                portfolio_manager_message.set(f"{action_label} could not open paper positions because no AI allocation plan exists yet.")
            return
        trades, events = apply_portfolio_plan(plan, prices)
        visible_trades = user_visible_ai_trades(trades)
        REALTIME_PNL_TRACKER.replace_ai_positions(visible_trades, reset_history=False)
        open_count = int((visible_trades["status"].eq("OPEN")).sum()) if not visible_trades.empty and "status" in visible_trades.columns else 0
        portfolio_trade_tick.set(portfolio_trade_tick.get() + 1)
        portfolio_manager_message.set(
            f"{action_label} click #{portfolio_click_count.get()}: synchronized {len(plan)} allocation targets, {open_count} open AI paper positions, and {len(events)} new rebalance events at {datetime.now().strftime('%H:%M:%S')}."
        )

    @reactive.Effect
    @reactive.event(input.build_ai_portfolio)
    def _build_ai_portfolio():
        if not is_admin():
            return
        session_info = market_session_status()
        if session_info["state"] != "Regular open":
            message = (
                "Simulation build is paused because the regular US market is closed. "
                "No paper positions were opened, closed, or rebalanced. Try again between 9:30 AM and 4:00 PM ET."
            )
            portfolio_manager_message.set(message)
            ui.notification_show(
                "当前为盘前、盘后或休市时段，AI 不会建立或调整模拟仓位。请在纽约时间 9:30–16:00 再试。"
                if input.language() == "zh"
                else message,
                type="warning",
                duration=8,
                session=session,
            )
            return
        if portfolio_build_busy.get():
            portfolio_manager_message.set("A Full AI build is already running. Live positions continue to mark to market while it finishes.")
            return
        portfolio_build_busy.set(True)
        portfolio_manager_message.set("Full AI build started. The app is scanning the next market batch and ranking the complete fresh cache in the background.")
        try:
            build_and_apply_full_ai_portfolio("Full AI portfolio build")
        except Exception as exc:
            portfolio_manager_message.set(f"Full AI build failed: {exc}")
        finally:
            portfolio_build_busy.set(False)

    def translated_portfolio_manager_message(message: str) -> str:
        if input.language() != "zh":
            return message
        text = str(message)
        if text == "AI portfolio manager is ready.":
            return "AI 组合管理器已就绪。"
        if text.startswith("Simulation build is paused because the regular US market is closed"):
            return "当前为盘前、盘后或休市时段，AI 不会建立、关闭或调整模拟仓位。请在纽约时间 9:30–16:00 再试。"
        if "No simulated positions were opened or rebalanced because the regular session is closed" in text:
            count_match = re.search(r"across (\d+) fresh cached symbols", text)
            plan_match = re.search(r"produced (\d+) allocation targets", text)
            count = count_match.group(1) if count_match else "若干"
            plans = plan_match.group(1) if plan_match else "若干"
            return f"盘后分析已刷新：覆盖 {count} 只缓存股票并生成 {plans} 个候选配置。当前不进行模拟建仓或调仓；盘前盘后价格与新闻仅作为下一次常规交易时段构建的分析信号。"
        if "could not open paper positions" in text:
            score_match = re.search(r"Best score ([0-9.]+).*minimum opportunity score ([0-9.]+)", text)
            if score_match:
                return f"无法打开模拟仓位。最高机会分数 {score_match.group(1)}，当前最低机会分数 {score_match.group(2)}。请降低阈值或扩大市场范围。"
            return "无法打开模拟仓位：当前没有 AI 分配计划。"
        if "synchronized" in text and "allocation targets" in text:
            match = re.search(r"synchronized (\d+) allocation targets, (\d+) open AI paper positions, and (\d+) new rebalance events", text)
            if match:
                return f"已同步 {match.group(1)} 个 AI 分配目标，目前有 {match.group(2)} 个打开中的 AI 模拟仓位，本次产生 {match.group(3)} 个调仓事件。"
            return "AI 组合已同步到模拟交易。"
        if "opened/synced" in text and "allocation targets" in text:
            match = re.search(r"click #(\d+): opened/synced (\d+) allocation targets, (\d+) visible AI paper positions, (\d+) rebalance events at ([0-9:]+)", text)
            if match:
                return f"第 {match.group(1)} 次点击：已生成并同步 {match.group(2)} 个 AI 分配目标，目前显示 {match.group(3)} 个 AI 模拟持仓，本次调仓事件 {match.group(4)} 个，时间 {match.group(5)}。"
            return "AI 组合已立即建仓并同步到模拟交易。"
        if "no positions opened" in text:
            return "本次点击没有打开模拟仓位。请检查股票池、数据源或降低最低机会分数。"
        if "No portfolio plan to apply" in text:
            score_match = re.search(r"Best score ([0-9.]+).*minimum opportunity score ([0-9.]+)", text)
            if score_match:
                return f"当前没有可应用的组合计划。最高分 {score_match.group(1)}，最低机会分数 {score_match.group(2)}。请降低阈值或扩大市场范围后重新构建。"
            return "当前没有可应用的组合计划。请先点击“构建 AI 组合”。"
        if text.startswith("Applied AI portfolio plan with"):
            match = re.search(r"with (\d+) paper trade events", text)
            count = match.group(1) if match else "0"
            return f"已将 AI 组合计划应用到模拟交易，生成 {count} 条模拟交易事件。"
        if text.startswith("AI portfolio build finished for"):
            count_match = re.search(r"for (\d+) symbols", text)
            count = count_match.group(1) if count_match else "若干"
            plan_match = re.search(r"created (\d+) paper order ideas", text)
            if plan_match:
                return f"AI 组合构建完成，已扫描 {count} 只股票，并生成 {plan_match.group(1)} 个模拟订单想法。"
            score_match = re.search(r"Best score ([0-9.]+).*minimum opportunity score ([0-9.]+)", text)
            if score_match:
                return f"AI 组合构建完成，已扫描 {count} 只股票，但没有生成模拟计划。最高分 {score_match.group(1)} 低于当前最低机会分数 {score_match.group(2)}。请降低阈值或扩大市场范围后重新构建。"
            return f"AI 组合构建完成，已扫描 {count} 只股票，但没有发现可执行候选。请尝试更大的市场范围、日线周期或降低最低分数。"
        if text.startswith("AI trade idea generation finished for"):
            count_match = re.search(r"for (\d+) symbols", text)
            count = count_match.group(1) if count_match else "若干"
            plan_match = re.search(r"created (\d+) paper order ideas", text)
            if plan_match:
                return f"AI 交易想法生成完成，已扫描 {count} 只股票，并生成 {plan_match.group(1)} 个模拟订单想法。"
            score_match = re.search(r"Best score ([0-9.]+).*minimum opportunity score ([0-9.]+)", text)
            if score_match:
                return f"AI 交易想法生成完成，但没有生成模拟计划。最高分 {score_match.group(1)} 低于当前最低机会分数 {score_match.group(2)}。请降低阈值后重试。"
            return f"AI 交易想法生成完成，已扫描 {count} 只股票，但没有发现可执行候选。"
        if "finished with" in text and "symbol errors" in text:
            return "扫描已完成，但部分股票数据失败。请查看状态或减少扫描范围。"
        return text

    @render.ui
    def portfolio_manager_status():
        if not on_portfolio_subpage("Build & Live"):
            return ui.div()
        return ui.div(translated_portfolio_manager_message(portfolio_manager_message.get()), class_="portfolio-view")

    @render.ui
    def market_session_status_card():
        if not on_portfolio_subpage("Build & Live"):
            return ui.div()
        reactive.invalidate_later(30)
        session_info = market_session_status()
        zh = input.language() == "zh"
        state_zh = {
            "Regular open": "正常交易中",
            "Pre-market": "盘前时段",
            "After-hours": "盘后时段",
            "Closed": "已休市",
        }
        note_zh = {
            "Regular open": "美股正常交易时段已开启，报价更新时模拟盈亏会随之变化。",
            "Pre-market": "盘前行情只用于分析；模拟持仓仍按上一正式收盘价估值。",
            "After-hours": "盘后行情只用于分析；AI 组合仍按下午 4:00 的正式收盘价估值。",
            "Closed": "美股当前休市，模拟盈亏保持在最近一次正式收盘价。",
        }
        state_class = "v" if session_info["state"] != "Closed" else "v neg"
        return ui.div(
            ui.div(
                ui.div("市场时段" if zh else "Market session", class_="k"),
                ui.div(state_zh.get(session_info["state"], session_info["state"]) if zh else session_info["state"], class_=state_class),
                class_="status-pill",
            ),
            ui.div(session_info["time"], class_="news-meta"),
            ui.div(note_zh.get(session_info["state"], session_info["note"]) if zh else session_info["note"], class_="portfolio-view"),
        )

    @render.ui
    def portfolio_quote_status():
        if not on_portfolio_subpage("Build & Live"):
            return ui.div()
        reactive.invalidate_later(0.5)
        session_info = market_session_status()
        zh = input.language() == "zh"
        trades = user_visible_ai_trades(read_portfolio_trades())
        symbols = []
        if not trades.empty and "symbol" in trades.columns:
            if "status" in trades.columns:
                trades = trades[trades["status"].fillna("").astype(str).str.upper().eq("OPEN")]
            symbols = trades["symbol"].dropna().astype(str).str.upper().unique().tolist()
        snapshots = MARKET_DATA_HUB.snapshots(symbols)
        feed = MARKET_DATA_HUB.status()
        mode = str(feed.get("mode") or "offline")
        connected = bool(feed.get("connected"))
        if "schwab-websocket" in mode:
            feed_label = "Schwab 实时流" if zh else "Schwab WebSocket"
        elif "schwab-rest" in mode:
            feed_label = "Schwab REST 降级" if zh else "Schwab REST fallback"
        elif "websocket" in mode:
            feed_label = "WebSocket 实时流" if zh else "WebSocket"
        elif connected:
            feed_label = "REST 降级" if zh else "REST fallback"
        else:
            feed_label = "离线" if zh else "Offline"
        if not snapshots:
            return ui.div(
                ui.div(
                    ui.div("行情流" if zh else "Market feed", class_="k"),
                    ui.div("等待实时行情" if zh else "Waiting for live quotes", class_="v"),
                    class_="status-pill",
                ),
                ui.div(zh_dynamic_message(feed.get("message")) if zh else str(feed.get("message") or ""), class_="portfolio-view"),
            )
        rows = []
        for symbol_name, snapshot in list(snapshots.items())[:12]:
            item = snapshot.to_dict()
            state = str(item["state"])
            state_text = ("实时" if state == "LIVE" else "过期") if zh else state
            age_text = f"{float(item['age_seconds']):.1f} 秒" if zh else f"{float(item['age_seconds']):.1f}s old"
            rows.append(
                ui.div(
                    ui.strong(symbol_name),
                    ui.span(money_value(item["price"])),
                    ui.span(zh_market_source(item["source"]) if zh else str(item["source"]), class_="news-meta"),
                    ui.div(
                        ui.div(("交易所：" if zh else "Exchange: ") + str(item["exchange_time"])),
                        ui.div(("服务器：" if zh else "Received: ") + str(item["received_at"])),
                        class_="times",
                    ),
                    ui.span(f"{state_text} · {age_text}", class_=f"feed-badge {state.lower()}"),
                    class_="quote-health-row",
                )
            )
        return ui.div(
            ui.div(
                ui.div("行情流" if zh else "Market feed", class_="k"),
                ui.div(feed_label, class_="v"),
                class_="status-pill",
            ),
            ui.div(*rows, class_="pulse-stack"),
            ui.div(
                "常规交易时段之外，行情只用于分析，模拟盈亏冻结在正式收盘估值。"
                if zh and session_info["state"] != "Regular open"
                else "每次收到新的实时行情事件后立即重算盈亏；如果数据变为过期，盈亏会冻结。"
                if zh
                else "Outside the regular session, market events are analysis-only and simulated P&L stays fixed at the official close."
                if session_info["state"] != "Regular open"
                else "P&L is recalculated on each fresh market event. If data becomes stale, valuation freezes until a fresh quote arrives.",
                class_="control-help",
            ),
            ui.div(zh_dynamic_message(feed.get("message")) if zh else str(feed.get("message") or ""), class_="news-meta"),
        )

    def money_value(value) -> str:
        try:
            return f"${float(value):,.2f}"
        except Exception:
            return str(value)

    def pct_value(value) -> str:
        try:
            return f"{float(value):.1%}"
        except Exception:
            return str(value)

    def schwab_realtime_quotes(symbols: list[str], wait_seconds: float = 0.0) -> dict[str, float]:
        clean_symbols = sorted({normalize_symbol(item) for item in symbols if str(item).strip()})
        if not clean_symbols:
            return {}
        MARKET_DATA_HUB.subscribe(f"{realtime_client_id}:valuation", clean_symbols)
        if market_session_status()["state"] != "Regular open":
            return {}
        if wait_seconds > 0:
            return MARKET_DATA_HUB.wait_for_live(clean_symbols, timeout=wait_seconds)
        return MARKET_DATA_HUB.prices(clean_symbols, require_live=True)

    def portfolio_live_prices(trades: pd.DataFrame) -> dict[str, float]:
        if portfolio_live_tracking_active.get() and not trades.empty and "symbol" in trades.columns:
            if "status" in trades.columns:
                open_symbols = trades.loc[trades["status"].eq("OPEN"), "symbol"].dropna().astype(str).tolist()
            else:
                open_symbols = trades["symbol"].dropna().astype(str).tolist()
            return schwab_realtime_quotes(open_symbols)
        return dict(portfolio_prices.get() or {})

    @reactive.Effect
    def _paper_margin_cycle():
        reactive.invalidate_later(60)
        if not margin_cycle_initialized["value"]:
            margin_cycle_initialized["value"] = True
            return
        ai_active = portfolio_live_tracking_active.get() and is_admin()
        manual_active = manual_live_tracking_active.get() and current_account()
        if not ai_active and not manual_active:
            return

        ai_trades = read_portfolio_trades() if ai_active else pd.DataFrame()
        if ai_active and not ai_trades.empty and "portfolio" in ai_trades.columns:
            ai_trades = mark_portfolio_to_market(ai_trades, portfolio_live_prices(ai_trades))
            portfolio_names = ai_trades.loc[ai_trades["status"].eq("OPEN"), "portfolio"].dropna().astype(str).unique().tolist()
            ai_configs = {name: ai_margin_config() for name in portfolio_names}
            if ai_configs:
                accrue_margin_costs(ai_trades, ai_configs, "portfolio")
                ai_trades, liquidation_events = enforce_margin_calls(ai_trades, ai_configs, "portfolio")
                save_portfolio_trades(ai_trades)
                if liquidation_events:
                    margin_message.set(f"Automatic AI paper liquidation closed {len(liquidation_events)} positions after a maintenance margin deficit.")
                with reactive.isolate():
                    portfolio_trade_tick.set(portfolio_trade_tick.get() + 1)

        manual_trades = read_owned_manual_trades() if manual_active else pd.DataFrame()
        if manual_active and not manual_trades.empty:
            manual_config = manual_margin_config()
            open_symbols = manual_trades.loc[manual_trades["status"].eq("OPEN"), "symbol"].dropna().astype(str).unique().tolist()
            manual_prices = schwab_realtime_quotes(open_symbols)
            manual_trades = mark_manual_to_market(manual_trades, manual_prices)
            manual_configs = {"Manual Paper Account": manual_config}
            with manual_storage():
                ensure_margin_account("Manual Paper Account", manual_config)
                accrue_margin_costs(manual_trades, manual_configs, "account")
                manual_trades, liquidation_events = enforce_margin_calls(manual_trades, manual_configs, "account")
                save_manual_trades(manual_trades)
            if liquidation_events:
                manual_trade_message.set(f"Margin call: {len(liquidation_events)} manual paper positions were automatically liquidated.")
            with reactive.isolate():
                manual_trade_tick.set(manual_trade_tick.get() + 1)
        with reactive.isolate():
            margin_tick.set(margin_tick.get() + 1)

    def append_pnl_history(series_id: str, pnl: float) -> list[tuple[float, float]]:
        now_ts = datetime.now().timestamp()
        history = portfolio_pnl_history.setdefault(series_id, [])
        if not history or now_ts - history[-1][0] >= 0.85:
            history.append((now_ts, float(pnl or 0.0)))
        del history[:-60]
        return history

    def pnl_sparkline(trade_id: str, pnl: float, zh: bool):
        if trade_id.startswith("card-portfolio-"):
            book = trade_id.removeprefix("card-portfolio-")
            history = REALTIME_PNL_TRACKER.history("ai", book, limit=120)
        else:
            history = []
        if not history:
            history = append_pnl_history(trade_id, pnl)
        values = [point[1] for point in history]
        changed = len(values) > 1 and abs(values[-1] - values[-2]) > 0.005
        if len(values) == 1:
            values = [values[0], values[0]]
        low = min(min(values), 0.0)
        high = max(max(values), 0.0)
        span = high - low if high != low else 1.0
        width = 240
        height = 52
        step = width / max(1, len(values) - 1)
        coords = []
        for idx, value in enumerate(values):
            x = idx * step
            y = height - ((value - low) / span * (height - 8)) - 4
            coords.append(f"{x:.1f},{y:.1f}")
        zero_y = height - ((0.0 - low) / span * (height - 8)) - 4
        path_d = " ".join(("M" if idx == 0 else "L") + point for idx, point in enumerate(coords))
        line_class = "spark-line pos" if values[-1] >= 0 else "spark-line neg"
        label = ("P&L 已变化" if changed else "报价已检查 / P&L 未变") if zh else ("P&L changed" if changed else "Quote checked / P&L unchanged")
        updated = datetime.fromtimestamp(history[-1][0]).strftime("%H:%M:%S")
        if market_session_status()["state"] != "Regular open":
            feed_state = "CLOSED"
            feed_text = "市场已休市" if zh else "MARKET CLOSED"
            feed_class = "stale"
        else:
            book = trade_id.removeprefix("card-portfolio-")
            trades = read_portfolio_trades()
            book_rows = trades[
                trades.get("portfolio", pd.Series(dtype=str)).fillna("").astype(str).eq(book)
                & trades.get("status", pd.Series(dtype=str)).fillna("").astype(str).eq("OPEN")
            ] if not trades.empty and "portfolio" in trades.columns and "status" in trades.columns else pd.DataFrame()
            symbols = book_rows["symbol"].dropna().astype(str).tolist() if not book_rows.empty and "symbol" in book_rows.columns else []
            snapshots = MARKET_DATA_HUB.snapshots(symbols)
            is_live = bool(symbols) and len(snapshots) == len(set(symbols)) and all(item.state() == "LIVE" for item in snapshots.values())
            feed_state = "LIVE" if is_live else "STALE"
            feed_text = ("实时" if is_live else "行情过期") if zh else feed_state
            feed_class = "live" if is_live else "stale"
        svg = (
            f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none">'
            f'<path d="{path_d}" fill="none" stroke-width="2.5" class="{line_class}"></path>'
            f'<line x1="0" y1="{zero_y:.1f}" x2="{width}" y2="{zero_y:.1f}" stroke="rgba(46,255,151,.14)" stroke-width="1"></line>'
            "</svg>"
        )
        return ui.div(
            ui.div(ui.span(label), ui.span(f"{feed_text} {updated}", class_=f"feed-badge {feed_class}"), class_="spark-head"),
            ui.HTML(svg),
            class_="pnl-spark",
        )

    @render.ui
    def portfolio_permission_status():
        if not on_portfolio_subpage("Build & Live"):
            return ui.div()
        zh = input.language() == "zh"
        opportunities = portfolio_opportunities_frame.get()
        if opportunities.empty or "selected_side" not in opportunities:
            long_count = 0
            short_count = 0
        else:
            long_count = int((opportunities["selected_side"] == "LONG").sum())
            short_count = int((opportunities["selected_side"] == "SHORT").sum())
        short_enabled = bool(input.portfolio_allow_short())
        if zh:
            note = "模拟做空已开启。下一次构建 AI 组合时，系统可以纳入做空候选。" if short_enabled else "模拟做空已关闭。下一次构建 AI 组合时只会使用做多候选。"
            if short_enabled and short_count == 0:
                note = "模拟做空已开启，但当前没有做空候选达到模型/风险阈值。"
            note += " 这个开关只影响下一次构建，不会修改已经打开的模拟持仓。"
        else:
            note = "Short simulations are ON. The next AI portfolio build may include short candidates." if short_enabled else "Short simulations are OFF. The next AI portfolio build will only use long candidates."
            if short_enabled and short_count == 0:
                note = "Short simulations are ON, but no short candidate currently meets the model/risk threshold."
            note += " This switch affects the next build, not already-open paper positions."
        return ui.div(
            ui.div(
                ui.div(ui.div("模拟做空" if zh else "Simulated shorts", class_="k"), ui.div(("开启" if short_enabled else "关闭") if zh else ("ON" if short_enabled else "OFF"), class_="v"), class_="status-pill"),
                ui.div(ui.div("做多候选" if zh else "Long candidates", class_="k"), ui.div(str(long_count), class_="v"), class_="status-pill"),
                ui.div(ui.div("做空候选" if zh else "Short candidates", class_="k"), ui.div(str(short_count), class_="v"), class_="status-pill"),
                class_="status-row",
            ),
            ui.div(note, class_="portfolio-view"),
        )

    @render.ui
    def ai_margin_status():
        if not on_portfolio_subpage("Build & Live"):
            return ui.div()
        zh = input.language() == "zh"
        margin_tick.get()
        trades = user_visible_ai_trades(mark_portfolio_to_market(read_portfolio_trades(), portfolio_live_prices(read_portfolio_trades())))
        if trades.empty or "portfolio" not in trades.columns:
            return ui.div("保证金账本将在下一次完整 AI 构建时开始记录。" if zh else "Margin ledger will start with the next Full AI build.", class_="portfolio-view")
        names = trades.loc[trades["status"].eq("OPEN"), "portfolio"].dropna().astype(str).unique().tolist()
        if not names:
            return ui.div("当前没有使用保证金的 AI 模拟持仓。" if zh else "No open AI paper exposure is using margin.", class_="portfolio-view")
        snapshots = [
            margin_snapshot(trades, ensure_margin_account(name, ai_margin_config()), ai_margin_config(), name, "portfolio")
            for name in names
        ]
        total_equity = sum(float(item["equity"]) for item in snapshots)
        total_gross = sum(float(item["gross_exposure"]) for item in snapshots)
        total_excess = sum(float(item["margin_excess"]) for item in snapshots)
        total_costs = sum(float(item["accrued_interest"]) + float(item["accrued_borrow_fees"]) for item in snapshots)
        calls = sum(1 for item in snapshots if item["margin_call"])
        return ui.div(
            ui.div(
                ui.div(ui.div("组合账户权益" if zh else "Combined equity", class_="k"), ui.div(money_value(total_equity), class_="v"), class_="status-pill"),
                ui.div(ui.div("总敞口" if zh else "Gross exposure", class_="k"), ui.div(money_value(total_gross), class_="v"), class_="status-pill"),
                ui.div(ui.div("剩余保证金" if zh else "Margin excess", class_="k"), ui.div(money_value(total_excess), class_="v neg" if total_excess < 0 else "v"), class_="status-pill"),
                ui.div(ui.div("利息与借券费" if zh else "Interest + borrow", class_="k"), ui.div(money_value(total_costs), class_="v"), class_="status-pill"),
                class_="status-row",
            ),
            ui.div(
                f"保证金追缴：{calls} 个。融资费用按 360 天基准每日累计；做空借券费率和组合保证金要求均为模拟估算，不是 Schwab 实时 locate 报价。"
                if zh
                else f"Margin calls: {calls}. Financing accrues daily on a 360-day basis; short borrow rates and portfolio-margin requirements are paper estimates, not a live Schwab locate quote.",
                class_="control-help",
            ),
            ui.div(zh_dynamic_message(margin_message.get()) if zh else margin_message.get(), class_="portfolio-view"),
        )

    @render.ui
    def simulated_portfolio_cards():
        if not on_portfolio_subpage("Build & Live"):
            return ui.div()
        zh = input.language() == "zh"
        visible_trades = user_visible_ai_trades(ai_portfolio_trades_marked())
        frame = build_named_portfolio_summaries(visible_trades, portfolio_opportunities_frame.get())
        plan_frame = portfolio_plan_frame.get()
        if frame.empty:
            return ui.div("暂无 AI 组合档案。" if zh else "No AI portfolio profiles are available yet.", class_="empty-state")
        cards = []
        for row in frame.itertuples(index=False):
            account = ensure_margin_account(str(row.portfolio), ai_margin_config())
            snapshot = margin_snapshot(visible_trades, account, ai_margin_config(), str(row.portfolio), "portfolio")
            trading_pnl = float(snapshot["realized_pnl"]) + float(snapshot["unrealized_pnl"])
            planned = pd.DataFrame()
            if not plan_frame.empty and "portfolio" in plan_frame.columns:
                planned = plan_frame[plan_frame["portfolio"].eq(row.portfolio)].head(4)
            elif not visible_trades.empty and "portfolio" in visible_trades.columns:
                planned = visible_trades[
                    visible_trades["portfolio"].eq(row.portfolio)
                    & visible_trades["status"].eq("OPEN")
                ].sort_values("target_weight", ascending=False).head(4)
            plan_items = []
            for plan_row in planned.itertuples(index=False):
                side = "做空" if zh and plan_row.side == "SHORT" else "做多" if zh and plan_row.side == "LONG" else plan_row.side
                plan_items.append(ui.div(f"{plan_row.symbol} {side} {pct_value(plan_row.target_weight)}", class_="news-meta"))
            cards.append(
                ui.div(
                    ui.div(zh_portfolio_name(row.portfolio) if zh else str(row.portfolio), class_="title"),
                    ui.div(zh_profile(row.profile) if zh else str(row.profile), class_="profile"),
                    ui.div(
                        ui.div(ui.div("持仓" if zh else "Holdings", class_="k"), ui.div(str(row.current_holdings), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("方向" if zh else "Direction", class_="k"), ui.div(zh_direction(row.long_short_direction) if zh else str(row.long_short_direction), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("未实现盈亏" if zh else "Unrealized P&L", class_="k"), ui.div(str(row.unrealized_pnl), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("已实现盈亏" if zh else "Realized P&L", class_="k"), ui.div(str(row.realized_pnl), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("胜率" if zh else "Win rate", class_="k"), ui.div(str(row.win_rate), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("最大回撤" if zh else "Max drawdown", class_="k"), ui.div(str(row.max_drawdown), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("账户权益" if zh else "Equity", class_="k"), ui.div(money_value(snapshot["equity"]), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("杠杆" if zh else "Leverage", class_="k"), ui.div(f"{float(snapshot['leverage']):.2f}x", class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("维持保证金余量" if zh else "Margin excess", class_="k"), ui.div(money_value(snapshot["margin_excess"]), class_="v neg" if float(snapshot["margin_excess"]) < 0 else "v"), class_="portfolio-stat"),
                        ui.div(ui.div("融资与借券费" if zh else "Financing + borrow", class_="k"), ui.div(money_value(float(snapshot["accrued_interest"]) + float(snapshot["accrued_borrow_fees"])), class_="v"), class_="portfolio-stat"),
                        class_="portfolio-stat-grid",
                    ),
                    ui.div(
                        ui.div("拟建仓" if zh else "Proposed allocation", class_="k"),
                        *(plan_items or [ui.div("等待构建" if zh else "Waiting for build", class_="news-meta")]),
                        class_="portfolio-view allocation-list",
                    ),
                    pnl_sparkline(f"card-portfolio-{row.portfolio}", trading_pnl, zh),
                    ui.div(zh_reason(str(row.ai_current_view)) if zh else str(row.ai_current_view), class_="portfolio-view portfolio-reason"),
                    class_="portfolio-card",
                )
            )
        return ui.div(*cards, class_="portfolio-grid")

    @render.ui
    def ai_portfolio_pnl_chart():
        if not on_portfolio_subpage("Build & Live"):
            return ui.div()
        zh = input.language() == "zh"
        trades = user_visible_ai_trades(ai_portfolio_trades_marked())
        if trades.empty or "portfolio" not in trades.columns:
            return ui.div("点击“构建 AI 组合”开始新的盈亏跟踪。" if zh else "Click Build AI portfolios to start a new P&L tracking run.", class_="empty-state")
        open_trades = trades[trades["status"].eq("OPEN")].copy() if "status" in trades.columns else trades
        if open_trades.empty:
            return ui.div("当前没有可跟踪的 AI 模拟持仓。" if zh else "No open AI paper positions to track.", class_="empty-state")
        histories = {}
        all_values = []
        for portfolio_name in open_trades["portfolio"].dropna().astype(str).unique():
            snapshot = margin_snapshot(
                trades,
                ensure_margin_account(portfolio_name, ai_margin_config()),
                ai_margin_config(),
                portfolio_name,
                "portfolio",
            )
            trading_pnl = float(snapshot["realized_pnl"]) + float(snapshot["unrealized_pnl"])
            key = f"chart-portfolio-{portfolio_name}"
            history = REALTIME_PNL_TRACKER.history("ai", portfolio_name, limit=600)
            if not history:
                history = append_pnl_history(key, trading_pnl)
            histories[portfolio_name] = history
            all_values.extend([point[1] for point in history])
        if not all_values:
            all_values = [0.0]
        low = min(min(all_values), 0.0)
        high = max(max(all_values), 0.0)
        span = high - low if high != low else 1.0
        width = 900
        height = 280
        colors = ["#7cffb2", "#38bdf8", "#facc15", "#fb7185", "#a78bfa", "#f97316"]
        paths = []
        legend = []
        for idx, (name, history) in enumerate(histories.items()):
            if not history:
                continue
            start = history[0][0]
            duration = max(1.0, history[-1][0] - start)
            coords = []
            for ts, value in history:
                x = ((ts - start) / duration) * (width - 60) + 40
                y = height - 35 - ((value - low) / span * (height - 70))
                coords.append(f"{x:.1f},{y:.1f}")
            color = colors[idx % len(colors)]
            path_d = " ".join(("M" if point_idx == 0 else "L") + point for point_idx, point in enumerate(coords))
            paths.append(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="2.5" class="spark-line"></path>')
            latest = history[-1][1]
            legend.append(
                ui.div(
                    ui.span("", style=f"background:{color}; width:10px; height:10px; border-radius:999px; display:inline-block;"),
                    ui.span(zh_portfolio_name(name) if zh else name.replace("AI ", "")),
                    ui.strong(money_value(latest)),
                    class_="watch-row",
                )
            )
        zero_y = height - 35 - ((0 - low) / span * (height - 70))
        svg = (
            f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none">'
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="#050b08"></rect>'
            f'<line x1="35" y1="{zero_y:.1f}" x2="{width - 15}" y2="{zero_y:.1f}" stroke="rgba(148,163,184,.45)" stroke-dasharray="5 5"></line>'
            + "".join(paths)
            + "</svg>"
        )
        return ui.div(
            ui.div(
                ui.span("最近一次构建后的实时模拟盈亏" if zh else "Live paper P&L since latest Build click"),
                ui.span(f"实时 {datetime.now().strftime('%H:%M:%S')}" if zh else f"LIVE {datetime.now().strftime('%H:%M:%S')}", class_="live-heartbeat"),
                class_="spark-head",
            ),
            ui.HTML(svg),
            ui.div(*legend, class_="pulse-stack"),
            class_="pnl-spark",
        )

    @render.ui
    def portfolio_plan_cards():
        if not on_portfolio_subpage("Holdings & Ideas"):
            return ui.div()
        zh = input.language() == "zh"
        frame = portfolio_plan_frame.get()
        if frame.empty:
            persisted = user_visible_ai_trades(read_portfolio_trades())
            if not persisted.empty and "status" in persisted.columns:
                frame = persisted[persisted["status"].eq("OPEN")].copy()
        if frame.empty:
            opportunities = portfolio_opportunities_frame.get()
            if not opportunities.empty and "score" in opportunities:
                max_score = float(opportunities["score"].max())
                min_score = float(input.portfolio_min_score())
                if max_score < min_score:
                    message = (
                        f"暂无建议配置：当前最高机会分数 {max_score:.2f} 低于最低机会分数 {min_score:.2f}。请降低最低机会分数后重新构建。"
                        if zh
                        else f"No proposed allocation: best opportunity score {max_score:.2f} is below the current minimum score {min_score:.2f}. Lower the minimum score and build again."
                    )
                else:
                    message = "暂无建议配置：候选股票可能缺少可用价格或仓位约束过严。" if zh else "No proposed allocation: candidates may be missing usable prices or position constraints are too tight."
            else:
                message = "暂无建议配置。点击“构建 AI 组合”，让 AI 管理器扫描新闻、K 线、技术信号和进化模型投票。" if zh else "No proposed allocation yet. Click Build AI portfolios to let the AI manager scan news, K-lines, technical signals, and evolved model votes."
            return ui.div(message, class_="empty-state")
        cards = []
        for row in frame.itertuples(index=False):
            side = str(row.side)
            shown_side = "做空" if zh and side == "SHORT" else "做多" if zh and side == "LONG" else side
            cards.append(
                ui.div(
                    ui.div(
                        ui.div(ui.div(zh_portfolio_name(getattr(row, "portfolio", "")) if zh else str(getattr(row, "portfolio", "")), class_="news-meta"), ui.div(str(row.symbol), class_="symbol")),
                        ui.div(shown_side, class_="badge short" if side == "SHORT" else "badge"),
                        class_="head",
                    ),
                    ui.div(
                        ui.div(ui.div("权重" if zh else "Weight", class_="k"), ui.div(pct_value(row.target_weight), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("数量" if zh else "Quantity", class_="k"), ui.div(str(row.quantity), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("入场价" if zh else "Entry", class_="k"), ui.div(money_value(row.entry_price), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("分数" if zh else "Score", class_="k"), ui.div(str(row.score), class_="v"), class_="portfolio-stat"),
                        class_="portfolio-stat-grid",
                    ),
                    ui.div(zh_reason(str(row.rationale)) if zh else str(row.rationale), class_="portfolio-view"),
                    class_="plan-card",
                )
            )
        return ui.div(ui.div(*cards, class_="plan-grid"), class_="plan-scroll")

    @render.ui
    def ai_portfolio_holding_cards():
        if not on_portfolio_subpage("Holdings & Ideas"):
            return ui.div()
        zh = input.language() == "zh"
        trades = user_visible_ai_trades(ai_portfolio_trades_marked())
        if trades.empty:
            return ui.div("暂无模拟持仓。点击“完整 AI 构建并启动模拟”后，系统会建仓并从 0 开始追踪盈亏。" if zh else "No paper holdings yet. Click Full AI build & start simulation to open simulated positions and track P&L from zero.", class_="empty-state")
        open_trades = trades[trades["status"] == "OPEN"].copy() if "status" in trades.columns else trades
        if open_trades.empty:
            return ui.div("暂无打开中的模拟持仓。已关闭的模拟记录仍会保留在验证历史中。" if zh else "No open paper holdings. Closed simulations remain available in validation history.", class_="empty-state")
        cards = []
        for row in open_trades.tail(12).itertuples(index=False):
            side = str(getattr(row, "side", ""))
            shown_side = "做空" if zh and side == "SHORT" else "做多" if zh and side == "LONG" else side
            cards.append(
                ui.div(
                    ui.div(
                        ui.div(ui.div(zh_portfolio_name(getattr(row, "portfolio", "")) if zh else str(getattr(row, "portfolio", "")), class_="news-meta"), ui.div(str(getattr(row, "symbol", "")), class_="symbol")),
                        ui.div(shown_side, class_="badge short" if side == "SHORT" else "badge"),
                        class_="head",
                    ),
                    ui.div(
                        ui.div(ui.div("数量" if zh else "Qty", class_="k"), ui.div(str(getattr(row, "quantity", "")), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("入场价" if zh else "Entry", class_="k"), ui.div(money_value(getattr(row, "entry_price", "")), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("当前价" if zh else "Current", class_="k"), ui.div(money_value(getattr(row, "current_price", "")), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("未实现" if zh else "Unrealized", class_="k"), ui.div(money_value(getattr(row, "unrealized_pnl", "")), class_="v"), class_="portfolio-stat"),
                        class_="portfolio-stat-grid",
                    ),
                    ui.div(zh_reason(str(getattr(row, "rationale", ""))) if zh else str(getattr(row, "rationale", "")), class_="portfolio-view"),
                    class_="plan-card",
                )
            )
        return ui.div(*cards, class_="holdings-scroll")

    @reactive.Effect
    @reactive.event(input.manual_submit_order)
    def _manual_submit_order():
        if not current_account():
            return
        manual_live_tracking_active.set(True)
        ticker = normalize_symbol(input.manual_symbol())
        execution_price = float(input.manual_limit_price() or 0)
        if execution_price <= 0:
            try:
                execution_price = schwab_realtime_quotes([ticker], wait_seconds=3.0).get(ticker) or 0.0
                if execution_price <= 0:
                    raise RuntimeError("No fresh live quote arrived within 3 seconds; the paper market order was not filled.")
            except Exception as exc:
                manual_trade_message.set(f"Paper order blocked: {exc}")
                return
        try:
            with manual_storage():
                trades, message = apply_manual_paper_order(
                    symbol=ticker,
                    action=input.manual_action(),
                    quantity=int(input.manual_qty()),
                    execution_price=execution_price,
                    order_type=input.manual_order_type(),
                    note="User manual paper order",
                    margin_config=manual_margin_config(),
                    borrow_class=str(input.manual_borrow_class() or "AUTO"),
                )
            manual_trade_message.set(message)
            manual_trade_tick.set(manual_trade_tick.get() + 1)
            update_manual_position_tracker(trades)
        except Exception as exc:
            manual_trade_message.set(f"Paper order failed: {exc}")

    @reactive.Calc
    def manual_trades_marked():
        reactive.invalidate_later(0.5)
        manual_trade_tick.get()
        trades = read_owned_manual_trades()
        if trades.empty:
            return trades
        if not manual_live_tracking_active.get():
            return trades
        prices = {}
        open_symbols = sorted(trades.loc[trades["status"].eq("OPEN"), "symbol"].dropna().astype(str).unique()) if "status" in trades else []
        prices.update(schwab_realtime_quotes(open_symbols))
        return mark_manual_to_market(trades, prices)

    @reactive.Effect
    @reactive.event(input.manual_reset_account)
    def _manual_reset_account():
        if not current_account():
            return
        manual_live_tracking_active.set(False)
        with manual_storage():
            save_manual_trades(empty_manual_trades())
            reset_margin_accounts(["Manual Paper Account"], manual_margin_config())
        update_manual_position_tracker(empty_manual_trades(), reset_history=True)
        manual_trade_message.set("Manual paper account was reset. Equity, fees, positions, and P&L now start from zero activity.")
        manual_trade_tick.set(manual_trade_tick.get() + 1)
        margin_tick.set(margin_tick.get() + 1)

    @render.ui
    def manual_trade_status():
        if not on_main_nav("Manual Paper Trading"):
            return ui.div()
        message = manual_trade_message.get()
        if input.language() == "zh":
            if message == "Manual paper account is ready.":
                message = "用户模拟账户已就绪。"
            elif message.startswith("Manual paper account was reset"):
                message = "模拟账户已重置，资金、费用、持仓和盈亏均从零重新开始。"
            elif message.startswith("Opened "):
                match = re.search(r"Opened (LONG|SHORT) paper position: (\d+) ([A-Z0-9.]+) @ \$([\d.]+)\.(.*)", message)
                if match:
                    message = f"已建立{zh_action(match.group(1))}模拟仓位：{match.group(2)} 股 {match.group(3)}，成交价 ${match.group(4)}。{zh_dynamic_message(match.group(5).strip())}"
                else:
                    message = "模拟仓位已建立。"
            elif message.startswith("Closed "):
                match = re.search(r"Closed (\d+) ([A-Z0-9.]+) (LONG|SHORT) shares\. Realized P&L: \$([-\d.]+)\.", message)
                if match:
                    message = f"已平仓 {match.group(1)} 股 {match.group(2)} {zh_action(match.group(3))}仓位，已实现盈亏 ${match.group(4)}。"
                else:
                    message = "模拟仓位已平仓。"
            elif message.startswith("No open "):
                message = "没有找到可平仓的对应模拟仓位。"
            elif message.startswith("No shares closed"):
                message = "没有可供平仓的对应持仓。"
            elif message.startswith("Paper order blocked"):
                detail = message.split(":", 1)[-1].strip()
                detail = detail.replace("No fresh live quote arrived within 3 seconds; the paper market order was not filled.", "3 秒内没有收到新的实时行情，因此模拟市价单未成交。")
                message = "模拟订单被风险规则阻止：" + detail
            elif message.startswith("Paper order failed"):
                message = "模拟订单失败：" + message.split(":", 1)[-1].strip()
        return ui.div(message, class_="portfolio-view")

    @render.ui
    def manual_summary_cards():
        if not on_main_nav("Manual Paper Trading"):
            return ui.div()
        summary = summarize_manual_trades(manual_trades_marked())
        metric_zh = {"Open positions": "当前持仓", "Unrealized P&L": "未实现盈亏", "Realized P&L": "已实现盈亏", "Total P&L": "总盈亏"}
        cards = []
        for row in summary.itertuples(index=False):
            cards.append(
                ui.div(
                    ui.div(metric_zh.get(str(row.metric), str(row.metric)) if input.language() == "zh" else str(row.metric), class_="k"),
                    ui.div(str(row.value), class_="v"),
                    class_="portfolio-stat",
                )
            )
        return ui.div(*cards, class_="portfolio-stat-grid")

    @render.ui
    def manual_margin_status():
        if not on_main_nav("Manual Paper Trading"):
            return ui.div()
        margin_tick.get()
        trades = manual_trades_marked()
        config = manual_margin_config()
        with manual_storage():
            margin_account = ensure_margin_account("Manual Paper Account", config)
            snapshot = margin_snapshot(trades, margin_account, config, "Manual Paper Account", "account")
        zh = input.language() == "zh"
        return ui.div(
            ui.div(
                ui.div(ui.div("账户净值" if zh else "Equity", class_="k"), ui.div(money_value(snapshot["equity"]), class_="v"), class_="portfolio-stat"),
                ui.div(ui.div("购买力" if zh else "Buying power", class_="k"), ui.div(money_value(snapshot["buying_power"]), class_="v"), class_="portfolio-stat"),
                ui.div(ui.div("总敞口" if zh else "Gross exposure", class_="k"), ui.div(money_value(snapshot["gross_exposure"]), class_="v"), class_="portfolio-stat"),
                ui.div(ui.div("杠杆" if zh else "Leverage", class_="k"), ui.div(f"{float(snapshot['leverage']):.2f}x", class_="v"), class_="portfolio-stat"),
                ui.div(ui.div("维持保证金" if zh else "Maintenance required", class_="k"), ui.div(money_value(snapshot["maintenance_requirement"]), class_="v"), class_="portfolio-stat"),
                ui.div(ui.div("剩余保证金" if zh else "Margin excess", class_="k"), ui.div(money_value(snapshot["margin_excess"]), class_="v neg" if float(snapshot["margin_excess"]) < 0 else "v"), class_="portfolio-stat"),
                ui.div(ui.div("融资利息" if zh else "Financing interest", class_="k"), ui.div(money_value(snapshot["accrued_interest"]), class_="v"), class_="portfolio-stat"),
                ui.div(ui.div("借券费用" if zh else "Stock borrow fees", class_="k"), ui.div(money_value(snapshot["accrued_borrow_fees"]), class_="v"), class_="portfolio-stat"),
                class_="portfolio-stat-grid",
            ),
            ui.div(
                "保证金追缴：模拟自动平仓已启动。" if zh and snapshot["margin_call"]
                else "MARGIN CALL - automatic paper liquidation is active."
                if snapshot["margin_call"]
                else f"{config.account_type} 模拟账户；有效杠杆上限为 {config.effective_max_leverage:.1f} 倍。借券可用性和费用在接入券商 locate 数据前均为估算。"
                if zh
                else f"{config.account_type} simulation; effective leverage ceiling {config.effective_max_leverage:.1f}x. Borrow availability and fees are estimates until a broker locate feed is connected.",
                class_="portfolio-view neg" if snapshot["margin_call"] else "portfolio-view",
            ),
        )

    @render.ui
    def manual_open_position_cards():
        if not on_main_nav("Manual Paper Trading"):
            return ui.div()
        trades = manual_trades_marked()
        if trades.empty:
            return ui.div("暂无用户模拟交易。" if input.language() == "zh" else "No manual paper trades yet.", class_="empty-state")
        open_trades = trades[trades["status"].eq("OPEN")].copy()
        if open_trades.empty:
            return ui.div("当前没有打开的用户模拟持仓。" if input.language() == "zh" else "No open manual paper positions.", class_="empty-state")
        cards = []
        for row in open_trades.tail(12).itertuples(index=False):
            side = str(row.side)
            zh = input.language() == "zh"
            shown_side = zh_action(side) if zh else side
            cards.append(
                ui.div(
                    ui.div(
                        ui.div(str(row.symbol), class_="symbol"),
                        ui.div(shown_side, class_="badge short" if side == "SHORT" else "badge"),
                        class_="head",
                    ),
                    ui.div(
                        ui.div(ui.div("数量" if zh else "Qty", class_="k"), ui.div(str(row.quantity), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("建仓价" if zh else "Entry", class_="k"), ui.div(money_value(row.entry_price), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("当前价" if zh else "Current", class_="k"), ui.div(money_value(row.current_price), class_="v"), class_="portfolio-stat"),
                        ui.div(ui.div("未实现盈亏" if zh else "Unrealized", class_="k"), ui.div(money_value(row.unrealized_pnl), class_="v"), class_="portfolio-stat"),
                        class_="portfolio-stat-grid",
                    ),
                    ui.div(
                        ("来源：AI 推荐方案" if zh else "Source: AI recommendation")
                        if pd.notna(getattr(row, "ai_plan_id", np.nan))
                        else zh_dynamic_message(getattr(row, "note", "")) if zh else str(getattr(row, "note", "")),
                        class_="portfolio-view",
                    ),
                    ui.div(
                        (f"AI 建议止损 {money_value(getattr(row, 'ai_stop_loss', np.nan))} · 止盈 {money_value(getattr(row, 'ai_take_profit', np.nan))}（未自动挂单）"
                         if zh else f"AI stop {money_value(getattr(row, 'ai_stop_loss', np.nan))} · Target {money_value(getattr(row, 'ai_take_profit', np.nan))} (not automatic orders)")
                        if pd.notna(getattr(row, "ai_plan_id", np.nan)) else "",
                        class_="news-meta",
                    ),
                    class_="plan-card",
                )
            )
        return ui.div(*cards, class_="plan-grid")

    @render.ui
    def manual_trade_history_table():
        if not on_main_nav("Manual Paper Trading"):
            return ui.div()
        trades = manual_trades_marked()
        if trades.empty:
            return ui.div(
                ui.div("暂无模拟交易记录" if input.language() == "zh" else "No paper trade history yet", class_="empty-title"),
                ui.div("提交第一笔用户模拟订单后，成交和盈亏记录会显示在这里。" if input.language() == "zh" else "Submitted paper orders and their P&L history will appear here."),
                class_="empty-state",
            )
        zh = input.language() == "zh"
        rows = []
        for row in trades.tail(100).iloc[::-1].itertuples(index=False):
            created = str(getattr(row, "created_at", ""))
            side = str(getattr(row, "side", ""))
            status = str(getattr(row, "status", ""))
            shown_side = zh_action(side) if zh else side
            shown_status = localize_cell_zh(status) if zh else status
            pnl = float(getattr(row, "realized_pnl", 0.0) or 0.0) if status == "CLOSED" else float(getattr(row, "unrealized_pnl", 0.0) or 0.0)
            rows.append(
                ui.div(
                    ui.div(
                        ui.div(f"{getattr(row, 'symbol', '')} · {shown_side}", class_="primary"),
                        ui.div(created, class_="secondary"),
                    ),
                    ui.div(ui.div("状态" if zh else "Status", class_="k"), ui.div(shown_status, class_="v"), class_="field"),
                    ui.div(ui.div("数量" if zh else "Qty", class_="k"), ui.div(str(getattr(row, "quantity", "")), class_="v"), class_="field"),
                    ui.div(ui.div("建仓价" if zh else "Entry", class_="k"), ui.div(money_value(getattr(row, "entry_price", 0.0)), class_="v"), class_="field"),
                    ui.div(ui.div("盈亏" if zh else "P&L", class_="k"), ui.div(money_value(pnl), class_="v"), class_="field"),
                    class_="history-row",
                )
            )
        return ui.div(*rows, class_="history-list")

    @render.data_frame
    def portfolio_opportunity_table():
        frame = portfolio_opportunities_frame.get()
        if frame.empty:
            return localized_data_grid(pd.DataFrame({"message": ["No AI opportunity ranking yet."]}), height="420px")
        return localized_data_grid(frame, filters=True, height="460px")

    @render.data_frame
    def portfolio_plan_table():
        frame = portfolio_plan_frame.get()
        if frame.empty:
            return localized_data_grid(pd.DataFrame({"message": ["No proposed AI portfolio yet."]}), height="360px")
        return localized_data_grid(frame, filters=True, height="360px")

    @reactive.Calc
    def ai_portfolio_trades_marked():
        reactive.invalidate_later(0.5)
        portfolio_trade_tick.get()
        trades = read_portfolio_trades()
        return mark_portfolio_to_market(trades, portfolio_live_prices(trades))

    @render.data_frame
    def ai_portfolio_summary_table():
        return localized_data_grid(summarize_portfolio(ai_portfolio_trades_marked()), height="240px")

    @render.data_frame
    def simulated_portfolio_summary_table():
        frame = build_named_portfolio_summaries(user_visible_ai_trades(ai_portfolio_trades_marked()), portfolio_opportunities_frame.get())
        return localized_data_grid(frame, filters=True, height="420px")

    @render.data_frame
    def ai_portfolio_trade_table():
        trades = ai_portfolio_trades_marked()
        if trades.empty:
            return localized_data_grid(pd.DataFrame({"message": ["No AI portfolio paper trades yet."]}), height="420px")
        return localized_data_grid(trades.tail(100), filters=True, height="480px")

    def validation_portfolio_trades_snapshot():
        portfolio_trade_tick.get()
        return read_portfolio_trades()

    def validation_trade_rows(frame: pd.DataFrame, title_col: str | None = None, limit: int = 8):
        zh = input.language() == "zh"
        if frame.empty:
            return ui.div("暂无验证记录。" if zh else "No validation records yet.", class_="empty-state")
        if "message" in frame.columns:
            message = str(frame["message"].iloc[0])
            return ui.div(zh_dynamic_message(message) if zh else message, class_="empty-state")
        cards = []
        for idx, row in enumerate(frame.head(limit).to_dict("records")):
            title = str(row.get(title_col, "")) if title_col and title_col in row else str(row.get("metric", row.get("area", f"Record {idx + 1}")))
            if zh:
                title = str(localize_cell_zh(title if not title.startswith("Record ") else f"记录 {idx + 1}"))
            fields = []
            for key, value in row.items():
                if key == title_col or key == "message":
                    continue
                fields.append(
                    ui.div(
                        ui.div(column_labels_zh.get(str(key), str(key).replace("_", " ")) if zh else str(key).replace("_", " "), class_="k"),
                        ui.div(str(localize_cell_zh(value)) if zh else str(value), class_="v"),
                        class_="field",
                    )
                )
            cards.append(
                ui.div(
                    ui.div(title, class_="row-title"),
                    ui.div(*fields, class_="row-fields"),
                    class_="validation-row-card",
                )
            )
        return ui.div(*cards, class_="validation-list")

    @render.ui
    def validation_kpi_table():
        if not on_portfolio_subpage("Validation"):
            return ui.div()
        paper_tick.get()
        frame = validation_kpis(read_trades(), validation_portfolio_trades_snapshot(), read_predictions())
        zh = input.language() == "zh"
        cards = []
        for row in frame.itertuples(index=False):
            cards.append(
                ui.div(
                    ui.div(str(localize_cell_zh(row.metric)) if zh else str(row.metric), class_="metric"),
                    ui.div(str(row.value), class_="value"),
                    ui.div(zh_dynamic_message(row.note) if zh else str(row.note), class_="note"),
                    class_="validation-kpi-card",
                )
            )
        return ui.div(*cards, class_="validation-kpi-grid")

    @render.ui
    def validation_equity_chart():
        if not on_portfolio_subpage("Validation"):
            return ui.div()
        paper_tick.get()
        zh = input.language() == "zh"
        events = validation_events(read_trades(), validation_portfolio_trades_snapshot())
        if events.empty:
            return ui.div(
                ui.div(ui.span("验证历史" if zh else "Validation history"), ui.strong("$0.00"), class_="chart-head"),
                ui.div("暂无验证盈亏历史。启动 AI 模拟或用户自主模拟交易后，系统会在这里记录。" if zh else "No validation P&L history yet. Start an AI simulation or manual paper trade to create records.", class_="empty-state"),
                class_="validation-chart",
            )
        events = events.copy()
        low = float(events["cumulative_pnl"].min())
        high = float(events["cumulative_pnl"].max())
        span = high - low if high != low else 1.0
        width = 900
        height = 250
        paths = []
        colors = {"AI Agent": "#38bdf8", "AI Portfolio": "#7cffb2"}
        for source, group in events.groupby("source"):
            group = group.sort_values("time")
            if group.empty:
                continue
            times = group["time"].astype("int64") // 10**9
            start = int(times.min())
            duration = max(1, int(times.max()) - start)
            coords = []
            for ts, value in zip(times, group["cumulative_pnl"]):
                x = ((int(ts) - start) / duration) * (width - 60) + 40
                y = height - 28 - ((float(value) - low) / span * (height - 56))
                coords.append(f"{x:.1f},{y:.1f}")
            path_d = " ".join(("M" if idx == 0 else "L") + point for idx, point in enumerate(coords))
            color = colors.get(str(source), "#facc15")
            paths.append(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"></path>')
        zero_y = height - 28 - ((0 - low) / span * (height - 56))
        latest = float(events["cumulative_pnl"].iloc[-1])
        svg = (
            f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none">'
            f'<rect width="{width}" height="{height}" fill="#050b08"></rect>'
            f'<line x1="32" y1="{zero_y:.1f}" x2="{width - 16}" y2="{zero_y:.1f}" stroke="rgba(148,163,184,.45)" stroke-dasharray="5 5"></line>'
            + "".join(paths)
            + "</svg>"
        )
        legend = []
        for source, group in events.groupby("source"):
            color = colors.get(str(source), "#facc15")
            legend.append(
                ui.div(
                    ui.span("", style=f"background:{color}; width:10px; height:10px; border-radius:999px; display:inline-block;"),
                    ui.span(str(localize_cell_zh(source)) if zh else str(source)),
                    ui.strong(money_value(float(group['cumulative_pnl'].iloc[-1]))),
                    class_="watch-row",
                )
            )
        return ui.div(
            ui.div(ui.span("累计验证盈亏" if zh else "Cumulative validation P&L"), ui.strong(money_value(latest)), class_="chart-head"),
            ui.HTML(svg),
            ui.div(*legend, class_="pulse-stack"),
            class_="validation-chart",
        )

    @render.ui
    def paper_agent_validation_table():
        if not on_portfolio_subpage("Validation"):
            return ui.div()
        paper_tick.get()
        return validation_trade_rows(paper_agent_validation(read_trades()), title_col="agent")

    @render.ui
    def evolution_validation_table():
        if not on_portfolio_subpage("Validation"):
            return ui.div()
        return validation_trade_rows(evolution_validation(read_predictions(), read_registry()), title_col="model")

    @render.ui
    def portfolio_validation_table():
        if not on_portfolio_subpage("Validation"):
            return ui.div()
        return validation_trade_rows(portfolio_validation(validation_portfolio_trades_snapshot()), title_col="area")

    @render.ui
    def validation_short_read():
        if not on_portfolio_subpage("Validation"):
            return ui.div()
        paper_tick.get()
        zh = input.language() == "zh"
        kpis = validation_kpis(read_trades(), validation_portfolio_trades_snapshot(), read_predictions())
        lookup = {str(row.metric): str(row.value) for row in kpis.itertuples(index=False)}
        portfolio_pnl = lookup.get("AI Portfolio P&L", "$0.00")
        open_positions = lookup.get("Open Portfolio Positions", "0")
        resolved_accuracy = lookup.get("Resolved Model Accuracy", "n/a")
        if zh:
            headline = "这是 AI 组合的可信度简报，不是新的交易建议。"
            copy = f"当前 AI 模拟组合有 {open_positions} 个打开仓位，组合累计模拟盈亏为 {portfolio_pnl}。模型准确率显示为 {resolved_accuracy}，如果还是 n/a，说明历史验证样本还不够。"
            footer = "简单说：先看模拟组合是否持续赚钱，再看回撤和胜率是否稳定，最后才考虑提高信任权重。"
            labels = [("组合盈亏", portfolio_pnl), ("打开仓位", open_positions), ("模型准确率", resolved_accuracy)]
        else:
            headline = "This is a trust read for the AI portfolio, not a new trade recommendation."
            copy = f"The AI portfolio currently has {open_positions} open simulated positions and cumulative simulated P&L of {portfolio_pnl}. Model accuracy is {resolved_accuracy}; n/a means the validation sample is still too early."
            footer = "Plainly: first check whether simulated P&L persists, then watch drawdown and win rate before raising trust."
            labels = [("Portfolio P&L", portfolio_pnl), ("Open positions", open_positions), ("Model accuracy", resolved_accuracy)]
        return ui.div(
            ui.div(headline, class_="headline"),
            ui.div(copy, class_="copy"),
            ui.div(
                *[ui.div(ui.div(label, class_="metric"), ui.div(value, class_="value"), class_="validation-kpi-card") for label, value in labels],
                class_="validation-kpi-grid",
            ),
            ui.div(footer, class_="copy"),
            class_="trust-read",
        )

    @reactive.Calc
    def market_index_frame():
        if not initial_data_requested["value"]:
            return pd.DataFrame()
        rows = []
        for ticker in parse_watchlist(input.index_watchlist(), max_symbols=10):
            try:
                market = load_market_data(ticker, 120, input.interval())
                data = market.data.dropna()
                if data.empty:
                    continue
                last = data.tail(1).iloc[0]
                prior = data.tail(min(20, len(data))).head(1).iloc[0]
                ret = (float(last["Close"]) / float(prior["Close"]) - 1) * 100 if float(prior["Close"]) else 0.0
                vol = data["Close"].pct_change().tail(20).std() * math.sqrt(252) * 100
                rows.append(
                    {
                        "symbol": ticker,
                        "last_price": round(float(last["Close"]), 3),
                        "recent_return_pct": round(float(ret), 2),
                        "annualized_vol_pct": round(float(vol), 2) if not math.isnan(float(vol)) else 0.0,
                        "market_source": market.source,
                        "last_candle": str(last["Date"]),
                    }
                )
            except Exception as exc:
                rows.append({"symbol": ticker, "last_price": None, "recent_return_pct": 0.0, "annualized_vol_pct": 0.0, "market_source": f"failed: {exc}", "last_candle": ""})
        return pd.DataFrame(rows)

    @render.data_frame
    def market_index_table():
        if not on_main_nav("GPT Market Analysis"):
            return localized_data_grid(pd.DataFrame())
        frame = market_index_frame()
        if frame.empty:
            return localized_data_grid(pd.DataFrame({"message": ["No index data loaded yet."]}), height="300px")
        return localized_data_grid(frame, filters=True, height="340px")

    @reactive.Effect
    @reactive.event(input.run_gpt_market_analysis)
    def _run_gpt_market_analysis():
        if not current_account():
            zh = input.language() == "zh"
            ui.notification_show("请登录后使用 GPT 分析。" if zh else "Sign in to run GPT analysis.", type="warning", session=session)
            return
        news_frame, _ = watchlist_news_data()
        gpt_market_message.set(
            analyze_market_with_gpt(
                market_index_frame(),
                notable_data_frame(),
                news_frame,
                language=str(input.language() or "en"),
            )
        )

    @render.text
    def gpt_market_analysis_text():
        if not on_main_nav("GPT Market Analysis"):
            return ""
        message = gpt_market_message.get()
        return zh_dynamic_message(message) if input.language() == "zh" else message

    @render.data_frame
    def market_status():
        req(is_admin())
        frame = status_frame(market_data().status)
        frame = pd.concat([frame, pd.DataFrame([schwab_trading_status()])], ignore_index=True)
        return localized_data_grid(frame, height="300px")

    @render.data_frame
    def news_status():
        _, _, _, _, status = news_data()
        return localized_data_grid(status_frame(status), height="430px")

    @render.data_frame
    def model_table():
        model_df, _, _ = model_outputs()
        if model_df.empty:
            return localized_data_grid(pd.DataFrame({"message": ["Not enough data to train models."]}))
        return localized_data_grid(model_df, filters=True, height="310px")

    @render.data_frame
    def ensemble_table():
        _, _, ensemble_df = model_outputs()
        if ensemble_df.empty:
            return localized_data_grid(pd.DataFrame({"message": ["No ensemble output yet."]}))
        return localized_data_grid(ensemble_df, height="150px")

    @render_plotly
    def backtest_chart():
        _, pred_df, _ = model_outputs()
        zh = input.language() == "zh"
        if pred_df.empty:
            fig = go.Figure()
            fig.add_annotation(text="数据不足，暂时无法回测。" if zh else "Not enough data to backtest.", showarrow=False)
            return fig
        fig = go.Figure()
        for model_name, group in pred_df.groupby("model"):
            rolling_hit = (group["actual_up"] == group["pred_up"]).rolling(20).mean()
            fig.add_trace(go.Scatter(x=group["Date"], y=rolling_hit, mode="lines", name=model_name))
        fig.add_hline(y=0.5, line_dash="dash", line_color="#a0aec0")
        fig.update_layout(
            height=480,
            yaxis=dict(title="最近 20 次信号滚动准确率" if zh else "20-signal rolling accuracy", range=[0, 1]),
            template="plotly_white",
            margin=dict(l=20, r=20, t=28, b=20),
            legend=dict(orientation="h"),
        )
        return fig

    @render.text
    def model_note():
        if input.language() == "zh":
            return (
                "当前版本的进化规则不会直接删除模型，而是根据验证准确率和校准损失降低表现较差模型的权重。"
                "正式版本应按不同市场状态进行滚动向前验证。"
            )
        return (
            "Evolution rule in this MVP: models are not deleted; they are down-weighted by validation accuracy "
            "and calibration loss. A production version should use walk-forward validation by market regime."
        )

    @render.data_frame
    def alerts_table():
        if not on_main_nav("Alerts"):
            return localized_data_grid(pd.DataFrame())
        _, news_score, _, _, _ = news_data()
        _, prob, _, _ = signal_snapshot()
        config = AlertRuleConfig(
            price_above=float(input.price_above()) if float(input.price_above()) > 0 else None,
            price_below=float(input.price_below()) if float(input.price_below()) > 0 else None,
            min_model_probability=float(input.prob_alert()),
            max_risk_volatility=float(input.vol_alert()),
        )
        alerts = evaluate_alerts(symbol(), feature_data(), news_score, prob, config)
        return localized_data_grid(alerts, filters=True, height="430px")

    @reactive.Effect
    @reactive.event(input.generate_order)
    def _generate_order():
        if not is_admin():
            return
        last, prob, label, _ = signal_snapshot()
        last_price = float(last["Close"])
        limit_price = float(input.limit_price()) if float(input.limit_price()) > 0 else None
        limits = RiskLimits(
            paper_mode=bool(input.allow_paper_mode()),
            allow_live_trading=env("ALLOW_LIVE_TRADING", "false").lower() == "true",
            max_order_value=float(input.max_order_value()),
            max_quantity=int(input.max_quantity()),
        )
        trade_confidence = prob if input.trade_action() == "BUY" else 1 - prob
        draft = make_order_draft(
            symbol=symbol(),
            action=input.trade_action(),
            quantity=int(input.trade_qty()),
            order_type=input.order_type(),
            limit_price=limit_price,
            last_price=last_price,
            confidence=trade_confidence,
            risk_label=label,
            limits=limits,
        )
        current_draft.set(draft)
        order_message.set("Draft generated. Review risk checks and confirm before submitting.")

    @reactive.Effect
    @reactive.event(input.submit_order)
    def _submit_order():
        if not is_admin():
            return
        draft = current_draft.get()
        if draft is None:
            order_message.set("No draft to submit. Generate an order draft first.")
            return
        if not bool(input.confirm_trade()):
            order_message.set("Submission blocked: confirmation checkbox is not selected.")
            return
        if draft.blocked:
            append_order_log(draft, "blocked")
            order_log_tick.set(order_log_tick.get() + 1)
            order_message.set("Submission blocked by pre-trade risk checks. Logged as blocked.")
            return
        if draft.mode == "paper":
            append_order_log(draft, "paper_submitted")
            order_log_tick.set(order_log_tick.get() + 1)
            order_message.set("Paper order submitted to local log. No broker order was sent.")
            return
        try:
            response = place_equity_order(draft)
            append_order_log(draft, "live_submitted", str(response))
            order_message.set(f"Live order submitted: {response}")
        except Exception as exc:
            append_order_log(draft, "live_failed", str(exc))
            order_message.set(f"Live order failed: {exc}")
        order_log_tick.set(order_log_tick.get() + 1)

    @render.ui
    def order_draft_view():
        if not on_main_nav("Schwab Link"):
            return ui.div()
        zh = input.language() == "zh"
        draft = current_draft.get()
        if draft is None:
            return ui.div("当前没有订单草稿。" if zh else "No active draft.")
        payload = draft_to_schwab_payload(draft)
        def translate_check(check: str) -> str:
            if not zh:
                return check
            text = str(check)
            replacements = {
                "Blocked:": "已拦截：",
                "Caution:": "警告：",
                "is not in trade whitelist.": "不在允许交易的股票列表中。",
                "quantity must be greater than zero.": "数量必须大于零。",
                "quantity exceeds": "数量超过",
                "estimated value exceeds": "估算订单金额超过",
                "current risk mode is High.": "当前为高风险模式。",
                "model confidence is weak.": "模型置信度较弱。",
                "Live trading disabled. This can only be submitted as paper trade.": "真实交易已禁用，只能提交为模拟交易。",
                "All configured pre-trade checks passed.": "所有已配置的交易前检查均已通过。",
            }
            for source, translated in replacements.items():
                text = text.replace(source, translated)
            return text
        checks = ui.tags.ul(*[ui.tags.li(translate_check(check)) for check in draft.risk_checks])
        return ui.div(
            ui.h4("当前订单草稿" if zh else "Current Draft"),
            ui.tags.table(
                ui.tags.tr(ui.tags.th("字段" if zh else "Field"), ui.tags.th("数值" if zh else "Value")),
                ui.tags.tr(ui.tags.td("草稿编号" if zh else "Draft ID"), ui.tags.td(draft.draft_id)),
                ui.tags.tr(ui.tags.td("模式" if zh else "Mode"), ui.tags.td("模拟" if zh and draft.mode == "paper" else draft.mode)),
                ui.tags.tr(ui.tags.td("股票代码" if zh else "Symbol"), ui.tags.td(draft.symbol)),
                ui.tags.tr(ui.tags.td("操作" if zh else "Action"), ui.tags.td(localize_cell_zh(draft.action) if zh else draft.action)),
                ui.tags.tr(ui.tags.td("数量" if zh else "Quantity"), ui.tags.td(str(draft.quantity))),
                ui.tags.tr(ui.tags.td("订单类型" if zh else "Order Type"), ui.tags.td(localize_cell_zh(draft.order_type) if zh else draft.order_type)),
                ui.tags.tr(ui.tags.td("估算金额" if zh else "Estimated Value"), ui.tags.td(f"${draft.estimated_value:.2f}")),
                ui.tags.tr(ui.tags.td("是否拦截" if zh else "Blocked"), ui.tags.td(("是" if draft.blocked else "否") if zh else str(draft.blocked))),
                class_="table table-sm",
            ),
            ui.h5("风险检查" if zh else "Risk Checks"),
            checks,
            ui.h5("Schwab 数据预览" if zh else "Schwab Payload Preview"),
            ui.tags.pre(str(payload)),
        )

    def translated_order_message(message: str) -> str:
        if input.language() != "zh":
            return message
        translations = {
            "Draft generated. Review risk checks and confirm before submitting.": "订单草稿已生成。请检查风险项并确认后再提交。",
            "No draft to submit. Generate an order draft first.": "没有可提交的草稿，请先生成订单草稿。",
            "Submission blocked: confirmation checkbox is not selected.": "提交已拦截：尚未勾选确认框。",
            "Submission blocked by pre-trade risk checks. Logged as blocked.": "交易前风险检查已拦截该订单，并已记录。",
            "Paper order submitted to local log. No broker order was sent.": "模拟订单已记录到本地，未向券商发送任何订单。",
        }
        return translations.get(str(message), str(message))

    @render.text
    def order_submit_status():
        if not on_main_nav("Schwab Link"):
            return ""
        return translated_order_message(order_message.get())

    @render.data_frame
    def order_log_table():
        if not on_main_nav("Schwab Link"):
            return localized_data_grid(pd.DataFrame())
        order_log_tick.get()
        return localized_data_grid(read_order_log().tail(50), filters=True, height="360px")

    @render.data_frame
    def strategy_signal_table():
        return localized_data_grid(strategy_signals(), filters=True, height="280px")

    @reactive.Effect
    @reactive.event(input.run_ai_paper)
    def _run_ai_paper():
        if not is_admin():
            return
        trades, events = run_ai_paper_cycle(
            symbol=symbol(),
            features=feature_data(),
            signals=strategy_signals(),
            quantity=int(input.paper_qty()),
            take_profit_pct=float(input.take_profit()),
            stop_loss_pct=float(input.stop_loss()),
        )
        paper_tick.set(paper_tick.get() + 1)
        if events.empty:
            paper_message.set("Simulation step complete. No strategy opened or closed a position.")
        else:
            paper_message.set("; ".join(f"{row.strategy}: {row.event}" for row in events.itertuples()))

    @reactive.Effect
    @reactive.event(input.run_watchlist_paper)
    def _run_watchlist_paper():
        if not is_admin():
            return
        event_count = 0
        errors = []
        for ticker in watchlist_symbols():
            try:
                market = load_market_data(ticker, min(int(input.days()), 240), input.interval())
                try:
                    news_result = fetch_multi_source_news(ticker, 1)
                    _, news_score, _ = score_news(news_result.items[:5])
                except Exception:
                    news_score = 0.0
                features = add_indicators(market.data, news_score)
                _, _, ensemble = train_models(features)
                prob = ensemble_probability(ensemble)
                signals = generate_strategy_signals(features, news_score, prob)
                _, events = run_ai_paper_cycle(
                    symbol=ticker,
                    features=features,
                    signals=signals,
                    quantity=int(input.paper_qty()),
                    take_profit_pct=float(input.take_profit()),
                    stop_loss_pct=float(input.stop_loss()),
                )
                event_count += len(events)
            except Exception as exc:
                errors.append(f"{ticker}: {exc}")
        paper_tick.set(paper_tick.get() + 1)
        if errors:
            paper_message.set(f"Watchlist paper cycle finished with {event_count} events and {len(errors)} errors: " + "; ".join(errors[:3]))
        else:
            paper_message.set(f"Watchlist paper cycle finished for {len(watchlist_symbols())} symbols with {event_count} trade events.")

    @render.text
    def paper_status():
        paper_tick.get()
        message = paper_message.get() or "AI paper trading is ready. Run a simulation step to let all agents act."
        if input.language() != "zh":
            return message
        if message == "AI paper trading is ready. Run a simulation step to let all agents act.":
            return "AI 策略模拟交易已就绪。运行一次模拟，让各个策略分别做出决策。"
        if message == "Simulation step complete. No strategy opened or closed a position.":
            return "本次模拟已完成，没有策略建立或关闭仓位。"
        match = re.search(r"Watchlist paper cycle finished for (\d+) symbols with (\d+) trade events", message)
        if match:
            return f"自选范围模拟周期已完成：分析 {match.group(1)} 只股票，产生 {match.group(2)} 条交易事件。"
        match = re.search(r"Watchlist paper cycle finished with (\d+) events and (\d+) errors", message)
        if match:
            return f"自选范围模拟周期已完成：产生 {match.group(1)} 条交易事件，发生 {match.group(2)} 个数据错误。"
        value = message.replace("opened LONG", "建立做多仓位").replace("opened SHORT", "建立做空仓位").replace(": closed", "：已平仓")
        return zh_dynamic_message(value)

    @reactive.Calc
    def paper_trades_marked():
        paper_tick.get()
        last, _, _, _ = signal_snapshot()
        return mark_symbol_to_market(read_trades(), symbol(), float(last["Close"]))

    @render.data_frame
    def paper_summary_table():
        return localized_data_grid(summarize_performance(paper_trades_marked()), height="260px")

    @render.data_frame
    def agent_trust_table():
        return localized_data_grid(trust_score_table(paper_trades_marked(), strategy_signals()), filters=True, height="300px")

    @render.data_frame
    def paper_trade_table():
        trades = paper_trades_marked()
        if trades.empty:
            return localized_data_grid(pd.DataFrame({"message": ["No simulated AI trades yet."]}), height="360px")
        cols = [
            "strategy",
            "symbol",
            "side",
            "quantity",
            "entry_price",
            "current_price",
            "status",
            "unrealized_pnl",
            "realized_pnl",
            "return_pct",
            "confidence",
            "entry_reason",
            "exit_reason",
        ]
        return localized_data_grid(trades[cols].tail(100), filters=True, height="420px")

    @render.text
    def schwab_link_summary():
        if not on_main_nav("Schwab Link"):
            return ""
        readiness = schwab_link_readiness()
        configured_count = sum(row["status"] in {"configured", "enabled"} for row in readiness)
        trading_status = schwab_trading_status()["status"]
        if input.language() == "zh":
            return f"Schwab 连接：{len(readiness)} 个连接项目中已有 {configured_count} 个完成配置。交易状态：{localize_cell_zh(trading_status)}。"
        return f"Schwab link: {configured_count}/{len(readiness)} connection items configured. Trading status: {trading_status}."

    @render.data_frame
    def schwab_link_table():
        if not on_main_nav("Schwab Link"):
            return localized_data_grid(pd.DataFrame())
        return localized_data_grid(pd.DataFrame(schwab_link_readiness()), filters=True, height="360px")

    @render.ui
    def live_trading_lock_banner():
        if not on_main_nav("Schwab Link"):
            return ui.div()
        locked = env("ALLOW_LIVE_TRADING", "false").lower() != "true"
        zh = input.language() == "zh"
        if locked:
            return ui.div(
                ui.strong("真实交易已锁定。" if zh else "Live trading is locked."),
                ui.p("下单功能仍在开发中。当前 Schwab 账户仅供只读访问；除非明确启用真实交易且用户确认订单，AI 建议始终只用于模拟。" if zh else "This execution feature is still under development. Schwab account access is read-only here; AI recommendations remain paper/simulation outputs unless live trading is explicitly enabled and the user confirms an order."),
                style="border: 1px solid rgba(245,158,11,.45); background: #151007; color: #ffd18a; border-radius: 8px; padding: 12px; margin-bottom: 14px;",
            )
        return ui.div(
            ui.strong("真实交易开关已启用。" if zh else "Live trading switch is enabled."),
            ui.p("请谨慎操作。每一笔真实订单仍必须检查草稿并由用户明确确认。" if zh else "Proceed carefully. Every live order still requires draft review and explicit confirmation."),
            style="border: 1px solid rgba(255,123,123,.45); background: #170909; color: #ffaaaa; border-radius: 8px; padding: 12px; margin-bottom: 14px;",
        )

    @reactive.Effect
    @reactive.event(input.refresh_schwab_account)
    def _refresh_schwab_account():
        if not is_admin():
            return
        try:
            schwab_account_numbers_frame.set(fetch_account_numbers())
            schwab_account_summary_value.set(account_summary_frame())
            schwab_positions_value.set(positions_frame())
            schwab_orders_value.set(orders_frame(int(input.account_order_days())))
            schwab_account_message.set("Schwab read-only account data refreshed. No order was submitted.")
        except Exception as exc:
            schwab_account_message.set(f"Could not refresh Schwab account data: {exc}")

    @render.text
    def schwab_account_status():
        if not on_main_nav("Schwab Link"):
            return ""
        message = schwab_account_message.get()
        if input.language() != "zh":
            return message
        if message == "Schwab read-only account view is ready. Click refresh to load balances, positions, and recent orders.":
            return "Schwab 只读账户页面已就绪。点击刷新即可加载余额、持仓和近期订单。"
        if message == "Schwab read-only account data refreshed. No order was submitted.":
            return "Schwab 只读账户数据已刷新，没有提交任何订单。"
        if message.startswith("Could not refresh Schwab account data:"):
            return "无法刷新 Schwab 账户数据：" + message.split(":", 1)[-1].strip()
        return zh_dynamic_message(message)

    @render.data_frame
    def schwab_account_numbers_table():
        if not on_main_nav("Schwab Link"):
            return localized_data_grid(pd.DataFrame())
        frame = schwab_account_numbers_frame.get()
        if frame.empty:
            return localized_data_grid(pd.DataFrame({"message": ["No linked account data loaded yet."]}), height="180px")
        display = frame.copy()
        if "hash_value" in display.columns:
            display["hash_value"] = display["hash_value"].astype(str).str[:8] + "..."
        return localized_data_grid(display, filters=True, height="220px")

    @render.data_frame
    def schwab_account_summary_table():
        if not on_main_nav("Schwab Link"):
            return localized_data_grid(pd.DataFrame())
        frame = schwab_account_summary_value.get()
        if frame.empty:
            return localized_data_grid(pd.DataFrame({"message": ["No account summary loaded yet."]}), height="260px")
        return localized_data_grid(frame, filters=True, height="320px")

    @render.data_frame
    def schwab_positions_table():
        if not on_main_nav("Schwab Link"):
            return localized_data_grid(pd.DataFrame())
        frame = schwab_positions_value.get()
        if frame.empty:
            return localized_data_grid(pd.DataFrame({"message": ["No positions loaded yet."]}), height="260px")
        return localized_data_grid(frame, filters=True, height="360px")

    @render.data_frame
    def schwab_orders_table():
        if not on_main_nav("Schwab Link"):
            return localized_data_grid(pd.DataFrame())
        frame = schwab_orders_value.get()
        if frame.empty:
            return localized_data_grid(pd.DataFrame({"message": ["No recent orders loaded yet."]}), height="260px")
        return localized_data_grid(frame, filters=True, height="360px")

    @render.text
    def replay_note():
        if input.language() == "zh":
            return "策略回放会使用近期历史 K 线进行轻量级模拟，用于估算各策略在当前规则下可能如何表现。"
        return "Replay is a lightweight historical dry-run over recent bars. It estimates how each strategy would have behaved with current rules."

    @render.data_frame
    def strategy_replay_table():
        _, news_score, _, _, _ = news_data()
        _, prob, _, _ = signal_snapshot()
        return localized_data_grid(replay_strategies(feature_data(), news_score, prob), filters=True, height="420px")

    @render.data_frame
    def confidence_breakdown_table():
        model_df, _, _ = model_outputs()
        signals = strategy_signals()
        last, prob, label, _ = signal_snapshot()
        rows = [
            {"component": "Ensemble", "signal": "Up probability", "value": f"{prob:.1%}", "note": "Weighted output from model table."},
            {"component": "Technical", "signal": "RSI", "value": f"{float(last['rsi_14']):.1f}", "note": "Mean reversion and risk input."},
            {"component": "Technical", "signal": "MA gap", "value": f"{float(last['ma_gap_10_20']):.2%}", "note": "Trend-following input."},
            {"component": "Risk", "signal": "Volatility", "value": f"{float(last['vol_20']):.1%}", "note": label},
        ]
        if not model_df.empty:
            for row in model_df.itertuples():
                rows.append({"component": "Model", "signal": row.model, "value": f"{row.latest_up_probability:.1%}", "note": f"weight {row.dynamic_weight:.1%}; {row.status}"})
        for row in signals.itertuples():
            rows.append({"component": "Strategy", "signal": row.strategy, "value": f"{row.action} ({row.confidence:.1%})", "note": row.reason})
        return localized_data_grid(pd.DataFrame(rows), filters=True, height="520px")

    @render.data_frame
    def data_health_table():
        req(is_admin())
        market = market_data()
        _, _, _, _, news_status_rows = news_data()
        last_candle = market.data["Date"].max()
        rows = [
            {"area": "Market", "provider": market.source, "status": "active", "detail": f"Last candle: {last_candle}"},
            {"area": "Market", "provider": "Interval", "status": market.interval, "detail": f"{len(market.data)} rows loaded"},
        ]
        rows.extend({"area": "Market", **row} for row in market.status)
        rows.extend({"area": "News", **row} for row in news_status_rows)
        rows.append({"area": "Trading", **schwab_trading_status()})
        return localized_data_grid(pd.DataFrame(rows), filters=True, height="520px")

    @render.data_frame
    def event_risk_table():
        _, news_score, keywords, _, _ = news_data()
        rows = [
            {"event_type": "Earnings", "status": "not connected", "risk": "medium", "note": "Will connect through Schwab/FMP/another calendar source later."},
            {"event_type": "FOMC / Rates", "status": "watchlist", "risk": "high for financials", "note": "Rate-sensitive stocks should be monitored through a calendar API before production."},
            {"event_type": "CPI / Inflation", "status": "watchlist", "risk": "medium", "note": "Macro surprises can move rates and financial stocks."},
            {"event_type": "News Sentiment", "status": "active", "risk": "high" if abs(news_score) > 0.35 else "normal", "note": f"score={news_score:.3f}; keywords={keywords}"},
            {"event_type": "Regulatory / Legal", "status": "keyword monitored", "risk": "medium", "note": "Triggered through news NLP keywords such as SEC, FINRA, lawsuit, investigation."},
        ]
        return localized_data_grid(pd.DataFrame(rows), filters=True, height="420px")

    @render.data_frame
    def portfolio_risk_table():
        trades = paper_trades_marked()
        if trades.empty:
            return localized_data_grid(pd.DataFrame({"message": ["No simulated portfolio exposure yet."]}), height="360px")
        open_trades = trades[trades["status"] == "OPEN"].copy()
        if open_trades.empty:
            return localized_data_grid(pd.DataFrame({"message": ["No open simulated positions."]}), height="360px")
        open_trades["market_value"] = open_trades["current_price"] * open_trades["quantity"]
        total_value = float(open_trades["market_value"].sum())
        grouped = open_trades.groupby("symbol", as_index=False).agg(
            market_value=("market_value", "sum"),
            unrealized_pnl=("unrealized_pnl", "sum"),
            positions=("trade_id", "count"),
        )
        grouped["portfolio_weight"] = grouped["market_value"] / total_value if total_value else 0
        grouped["concentration_flag"] = grouped["portfolio_weight"].apply(lambda x: "High" if x > 0.5 else "Normal")
        return localized_data_grid(grouped, filters=True, height="420px")


app = App(app_ui, server)
attach_account_routes(app)
