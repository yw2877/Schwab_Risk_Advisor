from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd

from engine.margin_simulator import (
    MarginConfig,
    ensure_margin_account,
    ensure_margin_trade_columns,
    validate_new_position,
)


MANUAL_TRADE_FILE = Path("data/manual_paper_trades.csv")


def empty_manual_trades() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "trade_id",
            "created_at",
            "closed_at",
            "symbol",
            "side",
            "quantity",
            "entry_price",
            "current_price",
            "exit_price",
            "status",
            "unrealized_pnl",
            "realized_pnl",
            "return_pct",
            "order_action",
            "order_type",
            "note",
            "account",
            "borrow_class",
            "borrow_rate",
            "maintenance_rate",
        ]
    )


def read_manual_trades() -> pd.DataFrame:
    if not MANUAL_TRADE_FILE.exists():
        return empty_manual_trades()
    try:
        trades = pd.read_csv(MANUAL_TRADE_FILE)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return empty_manual_trades()
    for col in [
        "quantity",
        "entry_price",
        "current_price",
        "exit_price",
        "unrealized_pnl",
        "realized_pnl",
        "return_pct",
    ]:
        if col in trades.columns:
            trades[col] = pd.to_numeric(trades[col], errors="coerce")
    if "account" not in trades.columns:
        trades["account"] = "Manual Paper Account"
    return ensure_margin_trade_columns(trades)


def save_manual_trades(trades: pd.DataFrame) -> None:
    MANUAL_TRADE_FILE.parent.mkdir(parents=True, exist_ok=True)
    normalized = empty_manual_trades() if trades.empty else ensure_margin_trade_columns(trades.copy())
    normalized.to_csv(MANUAL_TRADE_FILE, index=False)


def mark_manual_to_market(trades: pd.DataFrame, prices: dict[str, float]) -> pd.DataFrame:
    if trades.empty:
        return trades
    out = trades.copy()
    open_mask = out["status"].eq("OPEN")
    for idx, row in out[open_mask].iterrows():
        symbol = str(row["symbol"])
        price = prices.get(symbol)
        if price is None:
            continue
        direction = 1 if row["side"] == "LONG" else -1
        entry = float(row["entry_price"])
        qty = float(row["quantity"])
        out.loc[idx, "current_price"] = price
        out.loc[idx, "unrealized_pnl"] = (price - entry) * qty * direction
        out.loc[idx, "return_pct"] = (price / entry - 1) * direction if entry else 0.0
    return out


def apply_manual_paper_order(
    symbol: str,
    action: str,
    quantity: int,
    execution_price: float,
    order_type: str = "MARKET",
    note: str = "",
    margin_config: MarginConfig | None = None,
    borrow_class: str = "AUTO",
) -> tuple[pd.DataFrame, str]:
    now = datetime.now().isoformat(timespec="seconds")
    symbol = str(symbol).upper()
    action = str(action)
    order_type = str(order_type).upper()
    quantity = max(1, int(quantity))
    execution_price = float(execution_price)
    trades = read_manual_trades()
    config = margin_config or MarginConfig()
    account_name = "Manual Paper Account"
    account = ensure_margin_account(account_name, config)

    if action in {"BUY_TO_OPEN", "SELL_SHORT"}:
        side = "LONG" if action == "BUY_TO_OPEN" else "SHORT"
        allowed, margin_message, details = validate_new_position(
            trades=trades,
            account=account,
            config=config,
            account_name=account_name,
            account_column="account",
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=execution_price,
            borrow_class=borrow_class,
        )
        if not allowed:
            return trades, margin_message
        row = {
            "trade_id": str(uuid4()),
            "created_at": now,
            "closed_at": "",
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "entry_price": execution_price,
            "current_price": execution_price,
            "exit_price": "",
            "status": "OPEN",
            "unrealized_pnl": 0.0,
            "realized_pnl": 0.0,
            "return_pct": 0.0,
            "order_action": action,
            "order_type": order_type,
            "note": note,
            "account": account_name,
            "borrow_class": details.get("borrow_class", "N/A" if side == "LONG" else "EASY"),
            "borrow_rate": details.get("borrow_rate", 0.0),
            "maintenance_rate": details.get("maintenance_rate", config.maintenance_long_rate),
        }
        trades = pd.concat([trades, pd.DataFrame([row])], ignore_index=True) if not trades.empty else pd.DataFrame([row])
        save_manual_trades(trades)
        borrow_note = ""
        if side == "SHORT":
            borrow_note = f" Borrow: {row['borrow_class']} at {float(row['borrow_rate']):.2%} annualized (simulated)."
        return trades, f"Opened {side} paper position: {quantity} {symbol} @ ${execution_price:.2f}. {margin_message}{borrow_note}"

    close_side = "LONG" if action == "SELL_TO_CLOSE" else "SHORT"
    open_mask = trades["status"].eq("OPEN") & trades["symbol"].eq(symbol) & trades["side"].eq(close_side)
    open_trades = trades[open_mask].sort_values("created_at")
    if open_trades.empty:
        return trades, f"No open {close_side} paper position found for {symbol}."

    remaining = quantity
    closed_qty = 0
    realized_total = 0.0
    for idx, trade in open_trades.iterrows():
        if remaining <= 0:
            break
        trade_qty = int(trade["quantity"])
        close_qty = min(remaining, trade_qty)
        direction = 1 if close_side == "LONG" else -1
        realized = (execution_price - float(trade["entry_price"])) * close_qty * direction
        realized_total += realized
        closed_qty += close_qty
        remaining -= close_qty

        if close_qty == trade_qty:
            trades.loc[idx, "status"] = "CLOSED"
            trades.loc[idx, "closed_at"] = now
            trades.loc[idx, "exit_price"] = execution_price
            trades.loc[idx, "current_price"] = execution_price
            trades.loc[idx, "realized_pnl"] = float(trades.loc[idx, "realized_pnl"] or 0) + realized
            trades.loc[idx, "unrealized_pnl"] = 0.0
            trades.loc[idx, "return_pct"] = (execution_price / float(trade["entry_price"]) - 1) * direction
            trades.loc[idx, "order_action"] = action
            trades.loc[idx, "note"] = note
        else:
            trades.loc[idx, "quantity"] = trade_qty - close_qty
            closed_row = trade.copy()
            closed_row["trade_id"] = str(uuid4())
            closed_row["quantity"] = close_qty
            closed_row["status"] = "CLOSED"
            closed_row["closed_at"] = now
            closed_row["exit_price"] = execution_price
            closed_row["current_price"] = execution_price
            closed_row["realized_pnl"] = realized
            closed_row["unrealized_pnl"] = 0.0
            closed_row["return_pct"] = (execution_price / float(trade["entry_price"]) - 1) * direction
            closed_row["order_action"] = action
            closed_row["note"] = note
            trades = pd.concat([trades, pd.DataFrame([closed_row])], ignore_index=True)

    save_manual_trades(trades)
    if closed_qty == 0:
        return trades, f"No shares closed for {symbol}."
    return trades, f"Closed {closed_qty} {symbol} {close_side} shares. Realized P&L: ${realized_total:.2f}."


def summarize_manual_trades(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(
            [
                {"metric": "Open positions", "value": "0"},
                {"metric": "Unrealized P&L", "value": "$0.00"},
                {"metric": "Realized P&L", "value": "$0.00"},
                {"metric": "Total P&L", "value": "$0.00"},
            ]
        )
    open_count = int(trades["status"].eq("OPEN").sum()) if "status" in trades else 0
    unrealized = float(trades["unrealized_pnl"].fillna(0).sum()) if "unrealized_pnl" in trades else 0.0
    realized = float(trades["realized_pnl"].fillna(0).sum()) if "realized_pnl" in trades else 0.0
    return pd.DataFrame(
        [
            {"metric": "Open positions", "value": str(open_count)},
            {"metric": "Unrealized P&L", "value": f"${unrealized:.2f}"},
            {"metric": "Realized P&L", "value": f"${realized:.2f}"},
            {"metric": "Total P&L", "value": f"${unrealized + realized:.2f}"},
        ]
    )
