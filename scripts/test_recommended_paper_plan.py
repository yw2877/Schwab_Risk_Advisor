from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from engine import manual_paper_trading as manual
from engine import margin_simulator as margin


def order(symbol="AAA", action="BUY_TO_OPEN", quantity=5, current=0, target=5, price=100):
    short = action == "SELL_SHORT"
    return {
        "symbol": symbol, "action": action, "quantity": quantity,
        "current_quantity": current, "target_quantity": target, "reference_price": price,
        "stop_loss": price * (1.05 if short else 0.95),
        "take_profit": price * (0.9 if short else 1.1),
        "recommended_leverage": 1.0, "risk_profile": "MEDIUM",
    }


def blocked(frame, prices, config, plan_id, holdings, text):
    paths = [manual.MANUAL_TRADE_FILE, margin.MARGIN_ACCOUNT_FILE]
    before = [p.read_bytes() if p.exists() else None for p in paths]
    try:
        manual.apply_recommended_paper_plan(frame, prices, config, plan_id, holdings)
    except ValueError as exc:
        assert text in str(exc), str(exc)
    else:
        raise AssertionError("Expected the entire paper plan to be rejected")
    assert before == [p.read_bytes() if p.exists() else None for p in paths]


def test_plan(root):
    manual.MANUAL_TRADE_FILE = root / "trades.csv"
    margin.MARGIN_ACCOUNT_FILE = root / "accounts.csv"
    config = margin.MarginConfig(starting_equity=1000, max_leverage=1.0)
    orders = pd.DataFrame([order(), order("BBB", "SELL_SHORT", 2, 0, -2)])
    cash = margin.MarginConfig(starting_equity=1000, account_type="CASH", max_leverage=1.0)
    blocked(orders, {"AAA": 100, "BBB": 100}, cash, "cash-short", {}, "margin paper account")
    blocked(orders, {"AAA": 100}, config, "missing", {}, "fresh live quote")
    blocked(orders, {"AAA": 103, "BBB": 100}, config, "moved", {}, "2%")
    bad = orders.copy()
    bad["quantity"] = bad["quantity"].astype(float)
    bad.loc[1, "quantity"] = 0.5
    blocked(bad, {"AAA": 100, "BBB": 100}, config, "fractional", {}, "quantity")
    bad = orders.copy()
    bad.loc[1, "target_quantity"] = -3
    blocked(bad, {"AAA": 100, "BBB": 100}, config, "targets", {}, "target allocation")
    too_large = pd.DataFrame([order(), order("BBB", "SELL_SHORT", 10, 0, -10)])
    blocked(too_large, {"AAA": 100, "BBB": 100}, config, "too-large", {}, "leverage")
    trades, count = manual.apply_recommended_paper_plan(orders, {"AAA": 100, "BBB": 100}, config, "first", {})
    assert count == 2
    assert manual.manual_paper_holdings(trades) == {"AAA": 5, "BBB": -2}
    stored = manual.read_manual_trades()
    assert stored["ai_plan_id"].eq("first").all()
    assert stored["ai_stop_loss"].tolist() == [95, 105]
    assert float(margin.read_margin_accounts().iloc[0]["starting_equity"]) == 1000
    blocked(orders, {"AAA": 100, "BBB": 100}, config, "first", {}, "already")
    blocked(orders, {"AAA": 100, "BBB": 100}, config, "second", {}, "holdings")

    # New exposure would breach leverage if the exits were not processed first.
    rebalance = pd.DataFrame([
        order("CCC", "BUY_TO_OPEN", 8, 0, 8),
        order("AAA", "SELL_TO_CLOSE", 5, 5, 0),
        order("BBB", "BUY_TO_COVER", 2, -2, 0),
    ])
    trades, count = manual.apply_recommended_paper_plan(
        rebalance, {"AAA": 100, "BBB": 100, "CCC": 100}, config,
        "rebalance", {"AAA": 5, "BBB": -2},
    )
    assert count == 3 and manual.manual_paper_holdings(trades) == {"CCC": 8}
    assert len(trades[trades["status"].eq("CLOSED")]) == 2
    assert float(margin.read_margin_accounts().iloc[0]["starting_equity"]) == 1000
    reduce = pd.DataFrame([order("CCC", "SELL_TO_REDUCE", 3, 8, 5)])
    trades, _ = manual.apply_recommended_paper_plan(reduce, {"CCC": 100}, config, "reduce", {"CCC": 8})
    assert manual.manual_paper_holdings(trades) == {"CCC": 5}
    assert trades[trades["status"].eq("OPEN")]["ai_stop_loss"].iloc[0] == 95
    reverse = pd.DataFrame([
        order("CCC", "SELL_SHORT", 4, 5, -4),
        order("CCC", "SELL_TO_CLOSE", 5, 5, -4),
    ])
    trades, _ = manual.apply_recommended_paper_plan(reverse, {"CCC": 100}, config, "reverse", {"CCC": 5})
    assert manual.manual_paper_holdings(trades) == {"CCC": -4}
    blocked(reverse, {"CCC": 100}, config, "reverse", {"CCC": -4}, "already")
    invalid = pd.DataFrame([order("CCC", "BUY_TO_COVER", 5, -4, 0)])
    blocked(invalid, {"CCC": 100}, config, "over-close", {"CCC": -4}, "Not enough")


def main():
    with TemporaryDirectory() as temp:
        test_plan(Path(temp))
    print("Recommended paper plan tests passed.")


if __name__ == "__main__":
    main()
