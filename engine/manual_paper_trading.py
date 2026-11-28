from __future__ import annotations

from datetime import datetime
import math
import os
from pathlib import Path
from threading import RLock
from uuid import uuid4

import pandas as pd

from engine.margin_simulator import (
    MarginConfig,
    ensure_margin_account,
    ensure_margin_trade_columns,
    read_margin_accounts,
    reset_margin_accounts,
    validate_new_position,
)
from engine.paper_storage import paper_path


MANUAL_TRADE_FILE = Path("data/manual_paper_trades.csv")
MANUAL_ORDER_LOCK = RLock()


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
    path = paper_path(MANUAL_TRADE_FILE)
    if not path.exists():
        return empty_manual_trades()
    try:
        trades = pd.read_csv(path)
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
    for column in ["closed_at", "note"]:
        if column in trades:
            trades[column] = trades[column].fillna("").astype(object)
    return ensure_margin_trade_columns(trades)


def save_manual_trades(trades: pd.DataFrame) -> None:
    path = paper_path(MANUAL_TRADE_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = empty_manual_trades() if trades.empty else ensure_margin_trade_columns(trades.copy())
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        normalized.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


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


def _apply_manual_order(
    trades: pd.DataFrame,
    account: pd.Series | dict,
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
    config = margin_config or MarginConfig()
    account_name = "Manual Paper Account"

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
            raise ValueError(margin_message)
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
        borrow_note = ""
        if side == "SHORT":
            borrow_note = f" Borrow: {row['borrow_class']} at {float(row['borrow_rate']):.2%} annualized (simulated)."
        return trades, f"Opened {side} paper position: {quantity} {symbol} @ ${execution_price:.2f}. {margin_message}{borrow_note}"

    close_side = "LONG" if action == "SELL_TO_CLOSE" else "SHORT"
    open_mask = trades["status"].eq("OPEN") & trades["symbol"].eq(symbol) & trades["side"].eq(close_side)
    open_trades = trades[open_mask].sort_values("created_at")
    if open_trades.empty:
        raise ValueError(f"No open {close_side} paper position found for {symbol}.")
    if float(open_trades["quantity"].sum()) < quantity:
        raise ValueError(f"Not enough open {close_side} paper shares for {symbol}.")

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

    if closed_qty == 0:
        return trades, f"No shares closed for {symbol}."
    return trades, f"Closed {closed_qty} {symbol} {close_side} shares. Realized P&L: ${realized_total:.2f}."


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
    with MANUAL_ORDER_LOCK:
        trades = read_manual_trades()
        config = margin_config or MarginConfig()
        account = ensure_margin_account("Manual Paper Account", config)
        try:
            updated, message = _apply_manual_order(
                trades.copy(), account, symbol, action, quantity, execution_price,
                order_type, note, config, borrow_class,
            )
        except ValueError as exc:
            return trades, str(exc)
        save_manual_trades(updated)
        return updated, message


def manual_paper_holdings(trades: pd.DataFrame) -> dict[str, int]:
    if trades.empty:
        return {}
    opened = trades[trades["status"].eq("OPEN")].copy()
    opened["signed_quantity"] = opened["quantity"] * opened["side"].map({"LONG": 1, "SHORT": -1})
    return {str(symbol): int(quantity) for symbol, quantity in opened.groupby("symbol")["signed_quantity"].sum().items() if quantity}


def apply_recommended_paper_plan(
    orders: pd.DataFrame,
    prices: dict[str, float],
    config: MarginConfig,
    plan_id: str,
    expected_holdings: dict[str, int],
) -> tuple[pd.DataFrame, int]:
    """Validate every leg in memory before committing to the manual account."""
    actions = {"BUY_TO_OPEN", "SELL_SHORT", "SELL_TO_REDUCE", "SELL_TO_CLOSE", "BUY_TO_COVER"}
    if not plan_id or orders.empty:
        raise ValueError("No actionable paper plan is available.")
    with MANUAL_ORDER_LOCK:
        trades = read_manual_trades()
        if "ai_plan_id" in trades and trades["ai_plan_id"].eq(plan_id).any():
            raise ValueError("This paper plan has already been applied.")
        if manual_paper_holdings(trades) != {s: int(q) for s, q in expected_holdings.items() if q}:
            raise ValueError("Manual paper holdings do not match the holdings used to generate this plan.")
        if not math.isfinite(config.starting_equity) or config.starting_equity <= 0:
            raise ValueError("Paper account budget must be positive.")
        accounts = read_margin_accounts()
        matched = accounts[accounts["account_id"].eq("Manual Paper Account")] if not accounts.empty else accounts
        new_account = trades.empty
        account = {"starting_equity": config.starting_equity} if new_account else matched.iloc[-1] if not matched.empty else {"starting_equity": config.starting_equity}
        legs = []
        expected_targets = {}
        for row in orders.to_dict("records"):
            action = str(row.get("action", ""))
            if action in {"HOLD", "REVIEW_NO_FRESH_PRICE"}:
                continue
            if action not in actions:
                raise ValueError("Unknown paper order action.")
            if action == "SELL_SHORT" and config.account_type == "CASH":
                raise ValueError("Short selling requires a margin paper account.")
            symbol = str(row["symbol"]).upper()
            quantity = float(row["quantity"])
            price = float(prices.get(symbol, 0.0))
            reference = float(row["reference_price"])
            if not math.isfinite(quantity) or quantity <= 0 or not quantity.is_integer():
                raise ValueError(f"Invalid paper share quantity for {symbol}.")
            if not math.isfinite(price) or price <= 0:
                raise ValueError(f"No fresh live quote for {symbol}.")
            if not math.isfinite(reference) or reference <= 0 or abs(price / reference - 1) > 0.02:
                raise ValueError(f"Price moved more than 2% for {symbol}; generate a new plan.")
            if int(row["current_quantity"]) != int(expected_holdings.get(symbol, 0)):
                raise ValueError(f"Plan holdings are inconsistent for {symbol}.")
            expected_targets[symbol] = int(row["target_quantity"])
            if action in {"BUY_TO_OPEN", "SELL_SHORT"}:
                stop, target = float(row["stop_loss"]), float(row["take_profit"])
                bracketed = stop < price < target if action == "BUY_TO_OPEN" else target < price < stop
                if not math.isfinite(stop) or not math.isfinite(target) or not bracketed:
                    raise ValueError(f"Stop and target no longer bracket the live price for {symbol}.")
            legs.append((action, symbol, int(quantity), price, row))
        if not legs:
            raise ValueError("No actionable paper orders are available.")
        updated = mark_manual_to_market(trades.copy(), prices)
        # Free margin with exits before applying any new exposure.
        legs.sort(key=lambda leg: leg[0] in {"BUY_TO_OPEN", "SELL_SHORT"})
        note = f"AI recommendation paper plan {plan_id}"
        for action, symbol, quantity, price, row in legs:
            updated, _ = _apply_manual_order(
                updated, account, symbol, "SELL_TO_CLOSE" if action == "SELL_TO_REDUCE" else action,
                quantity, price, "MARKET", note, config,
            )
            changed = updated["note"].eq(note)
            updated.loc[changed, "ai_plan_id"] = plan_id
            if action in {"BUY_TO_OPEN", "SELL_SHORT"}:
                opened = changed & updated["symbol"].eq(symbol) & updated["status"].eq("OPEN")
                for column in ["stop_loss", "take_profit", "recommended_leverage", "risk_profile"]:
                    updated.loc[opened, f"ai_{column}"] = row.get(column)
        holdings = manual_paper_holdings(updated)
        if any(holdings.get(symbol, 0) != target for symbol, target in expected_targets.items()):
            raise ValueError("Paper order legs do not match the recommended target allocation.")
        if new_account or matched.empty:
            reset_margin_accounts(["Manual Paper Account"], config)
        save_manual_trades(updated)
        return updated, len(legs)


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
