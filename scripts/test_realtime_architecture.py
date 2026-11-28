from __future__ import annotations

import tempfile
import time
from pathlib import Path

import pandas as pd

from connectors.realtime_market import MarketDataHub, MarketSnapshot
import engine.realtime_pnl as realtime_pnl_module
from engine.realtime_pnl import RealtimePnLTracker
import connectors.schwab_trading as schwab_trading_module
from engine.trading import RiskLimits, make_order_draft


def test_market_event_snapshots() -> None:
    hub = MarketDataHub()
    now_ms = int(time.time() * 1000)
    quote = hub.ingest_event({"ev": "Q", "sym": "AAPL", "bp": 99.0, "ap": 101.0, "t": now_ms, "q": 1})
    assert quote is not None
    assert quote.price == 100.0
    assert quote.state() == "LIVE"
    trade = hub.ingest_event({"ev": "T", "sym": "AAPL", "p": 102.5, "t": now_ms + 1, "q": 2})
    assert trade is not None
    assert trade.price == 102.5
    assert hub.prices(["AAPL"], require_live=True) == {"AAPL": 102.5}
    stale = hub.ingest_event({"ev": "T", "sym": "OLD", "p": 50.0, "t": now_ms - 3_600_000, "q": 1})
    assert stale is not None
    assert stale.state() == "STALE"
    assert "OLD" not in hub.prices(["OLD"], require_live=True)


def test_official_close_survives_incremental_quotes() -> None:
    hub = MarketDataHub()
    now_ms = int(time.time() * 1000)
    first = hub.ingest_event(
        {
            "ev": "Q",
            "sym": "TSLA",
            "bp": 340.0,
            "ap": 342.0,
            "official_close": 327.51,
            "t": now_ms,
        },
        source="Schwab WebSocket",
    )
    assert first is not None
    assert first.official_close == 327.51

    update = hub.ingest_event(
        {"ev": "T", "sym": "TSLA", "p": 343.0, "t": now_ms + 1},
        source="Schwab WebSocket",
    )
    assert update is not None
    assert update.price == 343.0
    assert update.official_close == 327.51


def test_reference_close_enriches_without_replacing_live_mark() -> None:
    hub = MarketDataHub()
    now = time.time()
    hub.ingest_event({"ev": "T", "sym": "TSLA", "p": 343.0, "t": int(now * 1000)})
    hub._schwab_rest_snapshots = lambda _symbols: [
        MarketSnapshot(
            symbol="TSLA",
            price=341.0,
            bid=340.5,
            ask=341.5,
            last_trade=341.0,
            event_time=now,
            received_time=now,
            source="Schwab REST fallback",
            event_type="SNAPSHOT",
            official_close=327.51,
        )
    ]
    close, source = hub.reference_close("TSLA")
    snapshot = hub.snapshot("TSLA")
    assert close == 327.51
    assert source == "Schwab REST fallback"
    assert snapshot is not None
    assert snapshot.price == 343.0
    assert snapshot.official_close == 327.51


def test_shared_subscription_union() -> None:
    hub = MarketDataHub()
    hub.subscribe("user-a", ["AAPL", "TSLA"])
    hub.subscribe("user-b", ["TSLA", "NVDA"])
    assert hub.subscribed_symbols() == {"AAPL", "TSLA", "NVDA"}
    hub.unsubscribe("user-a")
    assert hub.subscribed_symbols() == {"TSLA", "NVDA"}
    hub.stop()


def test_schwab_stream_payload() -> None:
    hub = MarketDataHub()
    now_ms = int(time.time() * 1000)
    count = hub._ingest_schwab_stream_payload(
        {
            "data": [
                {
                    "service": "LEVELONE_EQUITIES",
                    "timestamp": now_ms,
                    "content": [
                        {"key": "AAPL", "1": 199.0, "2": 201.0, "3": 200.5, "15": 198.25, "34": now_ms}
                    ],
                }
            ]
        }
    )
    assert count == 1
    snapshot = hub.snapshot("AAPL", require_live=True)
    assert snapshot is not None
    assert snapshot.price == 200.0
    assert snapshot.official_close == 198.25
    assert snapshot.source == "Schwab WebSocket"


def test_event_driven_pnl() -> None:
    hub = MarketDataHub()
    with tempfile.TemporaryDirectory() as temp_dir:
        tracker = RealtimePnLTracker(hub, Path(temp_dir) / "pnl.csv")
        original_regular_market_open = realtime_pnl_module.regular_market_open
        realtime_pnl_module.regular_market_open = lambda: True
        try:
            trades = pd.DataFrame(
                [
                    {
                        "portfolio": "Growth",
                        "symbol": "AAPL",
                        "side": "LONG",
                        "quantity": 10,
                        "entry_price": 100.0,
                        "realized_pnl": 0.0,
                        "status": "OPEN",
                    },
                    {
                        "portfolio": "Long Short",
                        "symbol": "TSLA",
                        "side": "SHORT",
                        "quantity": 5,
                        "entry_price": 200.0,
                        "realized_pnl": 0.0,
                        "status": "OPEN",
                    },
                ]
            )
            tracker.replace_ai_positions(trades, reset_history=True)
            assert tracker.latest("ai", "Growth") == 0.0
            now_ms = int(time.time() * 1000)
            hub.ingest_event({"ev": "T", "sym": "AAPL", "p": 101.0, "t": now_ms, "q": 1})
            hub.ingest_event({"ev": "T", "sym": "TSLA", "p": 198.0, "t": now_ms + 1, "q": 1})
            assert tracker.latest("ai", "Growth") == 10.0
            assert tracker.latest("ai", "Long Short") == 10.0
            assert tracker.history("ai", "Growth")[0][1] == 0.0
            assert tracker.history("ai", "Growth")[-1][1] == 10.0
        finally:
            realtime_pnl_module.regular_market_open = original_regular_market_open


def test_live_order_freshness_guard() -> None:
    draft = make_order_draft(
        symbol="AAPL",
        action="BUY",
        quantity=1,
        order_type="MARKET",
        limit_price=None,
        last_price=100.0,
        confidence=0.8,
        risk_label="Low",
        limits=RiskLimits(paper_mode=False, allow_live_trading=True, trade_whitelist=("AAPL",)),
    )
    original_reader = schwab_trading_module.schwab_read_json
    original_market_open = schwab_trading_module.regular_market_open

    def fresh_reader(url: str, profile: str, **_kwargs):
        if "marketdata" in url:
            return {"AAPL": {"quote": {"mark": 100.5, "quoteTime": int(time.time() * 1000)}}}
        return {"securitiesAccount": {"currentBalances": {"buyingPower": 10_000}, "positions": []}}

    try:
        schwab_trading_module.regular_market_open = lambda: True
        schwab_trading_module.schwab_read_json = fresh_reader
        result = schwab_trading_module.validate_live_order_context(draft, "test-hash")
        assert result["quote_age_seconds"] <= 5

        def stale_reader(url: str, profile: str, **_kwargs):
            if "marketdata" in url:
                return {"AAPL": {"quote": {"mark": 100.5, "quoteTime": int((time.time() - 60) * 1000)}}}
            return {"securitiesAccount": {"currentBalances": {"buyingPower": 10_000}, "positions": []}}

        schwab_trading_module.schwab_read_json = stale_reader
        try:
            schwab_trading_module.validate_live_order_context(draft, "test-hash")
            raise AssertionError("Stale quote should block the order.")
        except RuntimeError as exc:
            assert "stale" in str(exc).lower()
    finally:
        schwab_trading_module.schwab_read_json = original_reader
        schwab_trading_module.regular_market_open = original_market_open


def main() -> None:
    test_market_event_snapshots()
    test_official_close_survives_incremental_quotes()
    test_reference_close_enriches_without_replacing_live_mark()
    test_shared_subscription_union()
    test_schwab_stream_payload()
    test_event_driven_pnl()
    test_live_order_freshness_guard()
    print("Realtime architecture tests passed.")


if __name__ == "__main__":
    main()
