from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from connectors.market_data import load_schwab_market_data
from connectors.news import fetch_multi_source_news
from engine.ai_paper_trading import generate_strategy_signals
from engine.ai_portfolio_manager import score_watchlist_opportunities
from engine.evolution import EvolutionConfig, run_evolution_cycle
from engine.market_scanner import (
    acquire_scan_worker_lock,
    merge_scan_cache,
    next_scan_batch,
    release_scan_worker_lock,
    write_scan_state,
)


EVOLUTION_LOCK = threading.Lock()


def scan_symbol(symbol: str, config: EvolutionConfig) -> tuple[list[dict], float, str]:
    from app import add_indicators, ensemble_probability, score_news, train_models

    market = load_schwab_market_data(symbol, 240, "daily")
    clean = market.data.dropna()
    if clean.empty:
        raise ValueError("No usable candles")
    price = float(clean.tail(1)["Close"].iloc[0])
    try:
        news_result = fetch_multi_source_news(symbol, 1)
        _, news_score, _ = score_news(news_result.items[:5])
    except Exception:
        news_score = 0.0
    features = add_indicators(market.data, news_score)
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
                "ensemble_probability": round(probability, 3),
                "evolved_score": round(evolved_score, 4),
                "evolved_decision": evolved_label,
            }
        )
    return rows, price, market.source


def run_batch(batch_size: int) -> int:
    from app import load_live_us_symbol_directory

    universe = sorted(
        load_live_us_symbol_directory(),
        key=lambda symbol: hashlib.sha1(str(symbol).encode("utf-8")).hexdigest(),
    )
    batch, _ = next_scan_batch(universe, max(2, min(100, batch_size)))
    write_scan_state(running=True, last_message=f"Scanning {len(batch)} symbols: {', '.join(batch[:8])}")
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
        metadata = agent_rows.groupby("symbol", as_index=False)[["news_score", "ensemble_probability", "market_source"]].first()
        opportunities = opportunities.merge(metadata, on="symbol", how="left")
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
        last_message=f"Completed batch of {len(batch)} symbols; cached {success_count}; errors {len(errors)}.",
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if not acquire_scan_worker_lock():
        return 0
    try:
        return run_batch(args.batch_size)
    finally:
        release_scan_worker_lock()


if __name__ == "__main__":
    raise SystemExit(main())
