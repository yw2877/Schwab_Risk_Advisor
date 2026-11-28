from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from connectors.config import env, load_dotenv
from connectors.market_data import load_schwab_market_data
from connectors.news import fetch_multi_source_news
from connectors.realtime_market import fetch_schwab_quote_rows
from engine.ai_paper_trading import generate_strategy_signals
from engine.ai_portfolio_manager import score_watchlist_opportunities
from engine.evolution import EvolutionConfig, run_evolution_cycle
from engine.market_scanner import (
    acquire_scan_worker_lock,
    full_market_screen_status,
    merge_scan_cache,
    read_full_market_screen,
    read_scan_cache,
    release_scan_worker_lock,
    select_deep_scan_batch,
    write_full_market_screen,
    write_scan_state,
)


EVOLUTION_LOCK = threading.Lock()
load_dotenv()


def scan_symbol(symbol: str, config: EvolutionConfig) -> tuple[list[dict], float, str]:
    from app import add_indicators, ensemble_probability, score_news, train_models

    market = load_schwab_market_data(symbol, 240, "daily")
    clean = market.data.dropna()
    if clean.empty:
        raise ValueError("No usable candles")
    price = float(clean.tail(1)["Close"].iloc[0])
    try:
        news_result = fetch_multi_source_news(symbol, 1)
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
    probability = ensemble_probability(ensemble)
    with EVOLUTION_LOCK:
        _, _, _, evolved_decision = run_evolution_cycle(
            symbol=symbol,
            features=features,
            news_score=news_score,
            ensemble_probability=probability,
            config=config,
        )
    decision_items = dict(zip(evolved_decision["item"], evolved_decision["value"])) if not evolved_decision.empty else {}
    evolved_score = float(str(decision_items.get("Evolved score", "0")).replace("%", "") or 0)
    evolved_label = str(decision_items.get("Decision", "NEUTRAL / HOLD"))
    rows = []
    for signal in generate_strategy_signals(features, news_score, probability).itertuples():
        rows.append(
            {
                "symbol": symbol,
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
                "ensemble_probability": round(probability, 3),
                "evolved_score": round(evolved_score, 4),
                "evolved_decision": evolved_label,
            }
        )
    return rows, price, market.source


def run_batch(batch_size: int, pinned_symbols: list[str] | None = None) -> int:
    from app import load_live_us_symbol_directory

    universe = list(dict.fromkeys(str(symbol).upper() for symbol in load_live_us_symbol_directory()))
    screen_refresh_seconds = max(60.0, float(env("FULL_MARKET_SCREEN_SECONDS", "300") or 300))
    screen_status = full_market_screen_status(len(universe), screen_refresh_seconds)
    screen = read_full_market_screen()
    quote_errors: list[str] = []
    write_scan_state(
        running=True,
        universe_size=len(universe),
        last_message=f"Preparing a full-market quote screen for {len(universe):,} listed symbols.",
    )
    if not screen_status.get("fresh") or int(screen_status.get("row_count", 0) or 0) < len(universe):
        quote_rows, quote_errors = fetch_schwab_quote_rows(universe, batch_size=500)
        candidate_screen = pd.DataFrame(quote_rows)
        available_count = int(candidate_screen.get("quote_available", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())
        minimum_usable = max(100, int(len(universe) * 0.60))
        if available_count >= minimum_usable or screen.empty:
            screen = write_full_market_screen(candidate_screen, len(universe), quote_errors)
        else:
            quote_errors.append(
                f"Only {available_count:,} quotes were available; retained the previous complete screen."
            )
    cache = read_scan_cache()
    batch, selection_state = select_deep_scan_batch(
        screen,
        cache,
        max(2, min(100, batch_size)),
        pinned_symbols=pinned_symbols or [],
        refresh_hours=max(0.25, float(env("MARKET_DEEP_REFRESH_HOURS", "6") or 6)),
    )
    write_scan_state(
        running=True,
        **selection_state,
        full_screen_count=int(screen["symbol"].nunique()) if not screen.empty else 0,
        full_screen_available=int(screen["quote_available"].sum()) if not screen.empty else 0,
        last_message=f"Full market screened; deep-analyzing {len(batch)} selected symbols: {', '.join(batch[:8])}",
    )
    rows: list[dict] = []
    prices: dict[str, float] = {}
    errors: list[str] = []
    config = EvolutionConfig()
    with ThreadPoolExecutor(max_workers=min(4, max(1, len(batch)))) as executor:
        futures = {executor.submit(scan_symbol, symbol, config): symbol for symbol in batch}
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                symbol_rows, price, _ = future.result()
                rows.extend(symbol_rows)
                prices[symbol] = price
            except Exception as exc:
                errors.append(f"{symbol}: {exc}")
    agent_rows = pd.DataFrame(rows)
    opportunities = score_watchlist_opportunities(agent_rows)
    if not opportunities.empty:
        opportunities["latest_price"] = opportunities["symbol"].map(prices)
        opportunities["scanned_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        merge_scan_cache(opportunities)
    success_count = int(opportunities["symbol"].nunique()) if not opportunities.empty else 0
    write_scan_state(
        running=False,
        last_batch_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        last_batch_size=len(batch),
        last_success_count=success_count,
        last_error_count=len(errors),
        last_message=(
            f"Screened {len(universe):,} listed symbols, then deep-analyzed {len(batch)} dynamic candidates; "
            f"cached {success_count}; deep errors {len(errors)}; quote batch errors {len(quote_errors)}."
        ),
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--pinned-symbols", default="")
    args = parser.parse_args()
    if not acquire_scan_worker_lock():
        return 0
    try:
        pinned = [symbol.strip().upper() for symbol in args.pinned_symbols.split(",") if symbol.strip()]
        return run_batch(args.batch_size, pinned_symbols=pinned)
    finally:
        release_scan_worker_lock()


if __name__ == "__main__":
    raise SystemExit(main())
