from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

import engine.manual_paper_trading as manual
import engine.margin_simulator as margin
import engine.market_scanner as scanner


def test_market_scan_cache(root: Path) -> None:
    scanner.SCAN_CACHE_FILE = root / "market_scan_cache.csv"
    scanner.SCAN_STATE_FILE = root / "market_scan_state.json"
    scanner.SCAN_LOCK_FILE = root / "market_scan_worker.lock"
    assert scanner.acquire_scan_worker_lock()
    assert not scanner.acquire_scan_worker_lock()
    scanner.release_scan_worker_lock()
    assert scanner.acquire_scan_worker_lock()
    scanner.release_scan_worker_lock()
    symbols = ["AAA", "BBB", "CCC", "DDD"]
    first, state = scanner.next_scan_batch(symbols, 3)
    assert first == ["AAA", "BBB", "CCC"]
    assert state["cursor"] == 3
    second, state = scanner.next_scan_batch(symbols, 3)
    assert second == ["DDD", "AAA", "BBB"]
    assert state["cycle"] == 1
    rows = pd.DataFrame(
        [
            {"symbol": "AAA", "score": 0.7, "latest_price": 10, "scanned_at": datetime.now(timezone.utc).isoformat()},
            {"symbol": "BBB", "score": 0.8, "latest_price": 20, "scanned_at": datetime.now(timezone.utc).isoformat()},
        ]
    )
    scanner.merge_scan_cache(rows)
    fresh = scanner.fresh_scan_cache(24)
    assert fresh["symbol"].tolist() == ["BBB", "AAA"]
    assert scanner.scan_cache_status(4, 24)["cached_count"] == 2


def test_margin_engine(root: Path) -> None:
    margin.MARGIN_ACCOUNT_FILE = root / "margin_accounts.csv"
    margin.MARGIN_EVENT_FILE = root / "margin_events.csv"
    config = margin.MarginConfig(starting_equity=100_000, account_type="REG_T", max_leverage=2.0)
    margin.reset_margin_accounts(["Test"], config)
    account = margin.ensure_margin_account("Test", config)
    empty = pd.DataFrame(columns=["portfolio", "status", "side", "quantity", "entry_price", "current_price", "unrealized_pnl", "realized_pnl"])

    allowed, _, details = margin.validate_new_position(
        empty, account, config, "Test", "portfolio", "AAA", "LONG", 1_000, 100
    )
    assert allowed
    assert details["snapshot"]["leverage"] == 1.0

    one_x = pd.DataFrame(
        [
            {
                "portfolio": "Test",
                "status": "OPEN",
                "side": "LONG",
                "symbol": "AAA",
                "quantity": 1_000,
                "entry_price": 100,
                "current_price": 100,
                "unrealized_pnl": 0,
                "realized_pnl": 0,
                "maintenance_rate": 0.25,
            }
        ]
    )
    allowed, _, details = margin.validate_new_position(
        one_x, account, config, "Test", "portfolio", "BBB", "LONG", 1_000, 100
    )
    assert allowed
    assert details["snapshot"]["leverage"] == 2.0
    rejected, message, _ = margin.validate_new_position(
        one_x, account, config, "Test", "portfolio", "BBB", "LONG", 1_100, 100
    )
    assert not rejected
    assert "initial margin" in message.lower() or "leverage" in message.lower()

    short_class, borrow_rate, maintenance_rate = margin.classify_borrow("PENNY", 3.0, config=config)
    assert short_class == "HARD"
    assert borrow_rate == config.hard_borrow_rate
    assert maintenance_rate == 1.0

    accounts = margin.read_margin_accounts()
    accounts.loc[accounts["account_id"].eq("Test"), "last_accrual_at"] = (
        datetime.now(timezone.utc) - timedelta(days=1)
    ).isoformat()
    margin.save_margin_accounts(accounts)
    leveraged = pd.concat([one_x, one_x.assign(symbol="BBB")], ignore_index=True)
    margin.accrue_margin_costs(leveraged, {"Test": config}, "portfolio")
    account = margin.ensure_margin_account("Test", config)
    assert float(account["accrued_interest"]) > 0

    crashed = leveraged.copy()
    crashed["current_price"] = 50
    crashed["unrealized_pnl"] = -50_000
    liquidated, events = margin.enforce_margin_calls(crashed, {"Test": config}, "portfolio")
    assert events
    assert (liquidated["status"] == "CLOSED").any()


def test_manual_trade_file_recovery(root: Path) -> None:
    manual.MANUAL_TRADE_FILE = root / "manual_paper_trades.csv"
    manual.MANUAL_TRADE_FILE.write_text("", encoding="utf-8")
    recovered = manual.read_manual_trades()
    assert recovered.empty
    assert "symbol" in recovered.columns
    manual.save_manual_trades(recovered)
    reread = pd.read_csv(manual.MANUAL_TRADE_FILE)
    assert reread.empty
    assert "trade_id" in reread.columns


if __name__ == "__main__":
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        test_market_scan_cache(root)
        test_margin_engine(root)
        test_manual_trade_file_recovery(root)
    print("simulation engine tests passed")
