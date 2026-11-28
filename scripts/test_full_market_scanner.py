from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

import engine.market_scanner as scanner


def synthetic_screen(count: int = 240) -> pd.DataFrame:
    rows = []
    for index in range(count):
        symbol = f"T{index:04d}"
        price = 2.0 + index * 0.75
        volume = 1_000.0 + (index % 31) * 4_000.0
        rows.append(
            {
                "symbol": symbol,
                "quote_available": True,
                "screen_status": "AVAILABLE",
                "price": price,
                "close_price": price * 0.99,
                "bid": price - 0.01,
                "ask": price + 0.01,
                "spread_pct": 0.02 / price,
                "net_percent_change": (index % 17) - 8,
                "total_volume": volume,
                "avg_10d_volume": max(1.0, volume / (1.0 + (index % 5) * 0.3)),
                "dollar_volume": price * volume,
                "is_shortable": index % 4 != 0,
                "screened_at": "2026-08-13T12:00:00+00:00",
            }
        )
    return pd.DataFrame(rows)


def test_every_symbol_survives_fast_screen() -> None:
    scored = scanner.score_full_market_screen(synthetic_screen())
    assert len(scored) == 240
    assert scored["symbol"].nunique() == 240
    assert scored["quote_available"].all()
    assert scored["fast_screen_score"].between(0.0, 1.0).all()
    assert {"LONG", "SHORT", "NEUTRAL"}.issuperset(set(scored["fast_direction"]))


def test_dynamic_deep_batch_includes_pins_and_exploration() -> None:
    screen = scanner.score_full_market_screen(synthetic_screen())
    batch, state = scanner.select_deep_scan_batch(
        screen,
        pd.DataFrame(),
        batch_size=30,
        pinned_symbols=["T0239"],
    )
    assert len(batch) == 30
    assert len(set(batch)) == 30
    assert "T0239" in batch
    assert state["eligible_count"] == 240
    assert state["deep_cursor"] > 0
    assert any(symbol not in set(screen.nlargest(20, "dollar_volume")["symbol"]) for symbol in batch)


def test_atomic_full_screen_round_trip() -> None:
    original_screen = scanner.FULL_MARKET_SCREEN_FILE
    original_state = scanner.FULL_MARKET_SCREEN_STATE_FILE
    original_scan_state = scanner.SCAN_STATE_FILE
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            scanner.FULL_MARKET_SCREEN_FILE = root / "full_market_screen.csv"
            scanner.FULL_MARKET_SCREEN_STATE_FILE = root / "full_market_screen_state.json"
            scanner.SCAN_STATE_FILE = root / "market_scan_state.json"
            written = scanner.write_full_market_screen(synthetic_screen(75), 75, [])
            restored = scanner.read_full_market_screen()
            status = scanner.full_market_screen_status(75, max_age_seconds=300)
            assert len(written) == 75
            assert len(restored) == 75
            assert status["row_count"] == 75
            assert status["available_count"] == 75
            assert status["complete"] is True
            assert status["fresh"] is True
    finally:
        scanner.FULL_MARKET_SCREEN_FILE = original_screen
        scanner.FULL_MARKET_SCREEN_STATE_FILE = original_state
        scanner.SCAN_STATE_FILE = original_scan_state


def main() -> None:
    test_every_symbol_survives_fast_screen()
    test_dynamic_deep_batch_includes_pins_and_exploration()
    test_atomic_full_screen_round_trip()
    print("Full-market scanner tests passed.")


if __name__ == "__main__":
    main()
