from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


from engine.paper_storage import paper_path


MARGIN_ACCOUNT_FILE = Path("data/paper_margin_accounts.csv")
MARGIN_EVENT_FILE = Path("data/paper_margin_events.csv")


@dataclass(frozen=True)
class MarginConfig:
    starting_equity: float = 100_000.0
    account_type: str = "REG_T"
    max_leverage: float = 2.0
    initial_long_rate: float = 0.50
    initial_short_rate: float = 0.50
    maintenance_long_rate: float = 0.25
    maintenance_short_rate: float = 0.30
    special_maintenance_rate: float = 0.50
    easy_borrow_rate: float = 0.005
    hard_borrow_rate: float = 0.15
    liquidation_buffer: float = 1.05

    @property
    def effective_max_leverage(self) -> float:
        account_type = str(self.account_type).upper()
        if account_type == "CASH":
            return 1.0
        if account_type == "REG_T":
            return min(2.0, max(1.0, float(self.max_leverage)))
        return min(4.0, max(1.0, float(self.max_leverage)))


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_time(value) -> datetime:
    try:
        parsed = pd.to_datetime(value, utc=True, errors="raise").to_pydatetime()
        return parsed
    except Exception:
        return _now()


def ensure_margin_trade_columns(trades: pd.DataFrame) -> pd.DataFrame:
    out = trades.copy()
    defaults = {
        "borrow_class": "EASY",
        "borrow_rate": 0.0,
        "maintenance_rate": 0.25,
        "closed_at": "",
        "exit_price": pd.NA,
    }
    for column, default in defaults.items():
        if column not in out.columns:
            out[column] = default
    for column in ["borrow_rate", "maintenance_rate"]:
        out[column] = pd.to_numeric(out[column], errors="coerce").fillna(0.0)
    return out


def classify_borrow(
    symbol: str,
    price: float,
    risk_score: float = 0.0,
    requested_class: str = "AUTO",
    config: MarginConfig | None = None,
) -> tuple[str, float, float]:
    cfg = config or MarginConfig()
    requested = str(requested_class or "AUTO").upper()
    if requested == "UNAVAILABLE" or price <= 0:
        return "UNAVAILABLE", 0.0, 1.0
    if requested == "HARD" or price < 5.0 or float(risk_score) >= 0.75:
        return "HARD", cfg.hard_borrow_rate, max(cfg.special_maintenance_rate, 1.0 if price < 5 else 0.50)
    return "EASY", cfg.easy_borrow_rate, cfg.maintenance_short_rate


def financing_rate_for_debit(debit: float) -> float:
    debit = max(0.0, float(debit))
    if debit < 25_000:
        return 0.11825
    if debit < 50_000:
        return 0.11325
    if debit < 100_000:
        return 0.10375
    if debit < 250_000:
        return 0.10325
    if debit < 500_000:
        return 0.10075
    return 0.10


def _empty_accounts() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "account_id",
            "starting_equity",
            "account_type",
            "max_leverage",
            "accrued_interest",
            "accrued_borrow_fees",
            "last_accrual_at",
            "margin_call_count",
            "forced_liquidation_count",
        ]
    )


def read_margin_accounts() -> pd.DataFrame:
    path = paper_path(MARGIN_ACCOUNT_FILE)
    if not path.exists():
        return _empty_accounts()
    try:
        frame = pd.read_csv(path)
    except Exception:
        return _empty_accounts()
    for column in [
        "starting_equity",
        "max_leverage",
        "accrued_interest",
        "accrued_borrow_fees",
        "margin_call_count",
        "forced_liquidation_count",
    ]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    return frame


def save_margin_accounts(accounts: pd.DataFrame) -> None:
    path = paper_path(MARGIN_ACCOUNT_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    accounts.to_csv(path, index=False)


def reset_margin_accounts(account_ids: list[str], config: MarginConfig) -> pd.DataFrame:
    accounts = read_margin_accounts()
    ids = list(dict.fromkeys(str(account_id) for account_id in account_ids if str(account_id)))
    if accounts.empty:
        accounts = _empty_accounts()
    if ids:
        accounts = accounts[~accounts["account_id"].astype(str).isin(ids)].copy()
    now = _now().isoformat(timespec="seconds")
    rows = [
        {
            "account_id": account_id,
            "starting_equity": float(config.starting_equity),
            "account_type": str(config.account_type).upper(),
            "max_leverage": float(config.effective_max_leverage),
            "accrued_interest": 0.0,
            "accrued_borrow_fees": 0.0,
            "last_accrual_at": now,
            "margin_call_count": 0,
            "forced_liquidation_count": 0,
        }
        for account_id in ids
    ]
    if rows:
        incoming = pd.DataFrame(rows)
        accounts = incoming if accounts.empty else pd.concat([accounts, incoming], ignore_index=True)
    save_margin_accounts(accounts)
    return accounts


def ensure_margin_account(account_id: str, config: MarginConfig) -> pd.Series:
    accounts = read_margin_accounts()
    match = accounts[accounts["account_id"].astype(str).eq(str(account_id))] if not accounts.empty else pd.DataFrame()
    if match.empty:
        accounts = reset_margin_accounts([account_id], config)
        match = accounts[accounts["account_id"].astype(str).eq(str(account_id))]
    return match.iloc[-1]


def _account_trades(trades: pd.DataFrame, account_name: str, account_column: str) -> pd.DataFrame:
    if trades.empty:
        return trades.copy()
    if account_column not in trades.columns:
        return trades.copy()
    return trades[trades[account_column].astype(str).eq(str(account_name))].copy()


def margin_snapshot(
    trades: pd.DataFrame,
    account: pd.Series | dict,
    config: MarginConfig,
    account_name: str,
    account_column: str,
) -> dict[str, float | str | bool]:
    frame = ensure_margin_trade_columns(_account_trades(trades, account_name, account_column))
    open_frame = frame[frame["status"].astype(str).eq("OPEN")].copy() if not frame.empty else frame
    realized = float(pd.to_numeric(frame.get("realized_pnl", 0), errors="coerce").fillna(0).sum()) if not frame.empty else 0.0
    unrealized = float(pd.to_numeric(open_frame.get("unrealized_pnl", 0), errors="coerce").fillna(0).sum()) if not open_frame.empty else 0.0
    interest = float(account.get("accrued_interest", 0) or 0)
    borrow_fees = float(account.get("accrued_borrow_fees", 0) or 0)
    starting_equity = float(account.get("starting_equity", config.starting_equity) or config.starting_equity)
    equity = starting_equity + realized + unrealized - interest - borrow_fees

    long_value = 0.0
    short_value = 0.0
    initial_requirement = 0.0
    maintenance_requirement = 0.0
    for row in open_frame.itertuples(index=False):
        price = float(getattr(row, "current_price", 0) or 0)
        quantity = abs(float(getattr(row, "quantity", 0) or 0))
        market_value = price * quantity
        if str(getattr(row, "side", "LONG")) == "SHORT":
            short_value += market_value
            initial_requirement += market_value * config.initial_short_rate
            stored_rate = float(getattr(row, "maintenance_rate", 0) or 0)
            if price < 5:
                maintenance_requirement += max(market_value, 2.50 * quantity)
            else:
                maintenance_requirement += max(market_value * max(config.maintenance_short_rate, stored_rate), 5.0 * quantity)
        else:
            long_value += market_value
            initial_requirement += market_value * config.initial_long_rate
            stored_rate = float(getattr(row, "maintenance_rate", 0) or 0)
            maintenance_requirement += market_value * max(config.maintenance_long_rate, stored_rate)

    gross = long_value + short_value
    net = long_value - short_value
    leverage = gross / equity if equity > 0 else float("inf") if gross else 0.0
    margin_debit = max(0.0, gross - max(0.0, equity))
    margin_excess = equity - maintenance_requirement
    initial_excess = equity - initial_requirement
    leverage_room = max(0.0, equity * config.effective_max_leverage - gross)
    buying_power = max(0.0, min(leverage_room, initial_excess / max(config.initial_long_rate, 0.01)))
    return {
        "account_id": str(account_name),
        "starting_equity": starting_equity,
        "equity": equity,
        "long_market_value": long_value,
        "short_market_value": short_value,
        "gross_exposure": gross,
        "net_exposure": net,
        "leverage": leverage,
        "initial_requirement": initial_requirement,
        "maintenance_requirement": maintenance_requirement,
        "initial_excess": initial_excess,
        "margin_excess": margin_excess,
        "margin_debit": margin_debit,
        "buying_power": buying_power,
        "accrued_interest": interest,
        "accrued_borrow_fees": borrow_fees,
        "unrealized_pnl": unrealized,
        "realized_pnl": realized,
        "margin_call": bool(gross > 0 and margin_excess < 0),
    }


def validate_new_position(
    trades: pd.DataFrame,
    account: pd.Series | dict,
    config: MarginConfig,
    account_name: str,
    account_column: str,
    symbol: str,
    side: str,
    quantity: float,
    price: float,
    borrow_class: str = "AUTO",
    risk_score: float = 0.0,
) -> tuple[bool, str, dict]:
    side = str(side).upper()
    borrow_type, borrow_rate, maintenance_rate = classify_borrow(symbol, price, risk_score, borrow_class, config)
    if side == "SHORT" and borrow_type == "UNAVAILABLE":
        return False, f"Short locate unavailable for {symbol}; simulated order rejected.", {}
    row = {
        account_column: account_name,
        "status": "OPEN",
        "side": side,
        "quantity": float(quantity),
        "current_price": float(price),
        "entry_price": float(price),
        "unrealized_pnl": 0.0,
        "realized_pnl": 0.0,
        "borrow_class": borrow_type,
        "borrow_rate": borrow_rate if side == "SHORT" else 0.0,
        "maintenance_rate": maintenance_rate if side == "SHORT" else config.maintenance_long_rate,
    }
    existing = ensure_margin_trade_columns(trades)
    projected = pd.DataFrame([row]) if existing.empty else pd.concat([existing, pd.DataFrame([row])], ignore_index=True, sort=False)
    snapshot = margin_snapshot(projected, account, config, account_name, account_column)
    if snapshot["equity"] <= 0:
        return False, "Order rejected because simulated account equity is not positive.", snapshot
    if snapshot["initial_requirement"] > snapshot["equity"] + 1e-6:
        return False, "Order rejected: projected Reg T initial margin requirement exceeds account equity.", snapshot
    if snapshot["leverage"] > config.effective_max_leverage + 1e-6:
        return False, f"Order rejected: projected leverage {snapshot['leverage']:.2f}x exceeds the {config.effective_max_leverage:.2f}x limit.", snapshot
    details = {
        "borrow_class": borrow_type,
        "borrow_rate": borrow_rate if side == "SHORT" else 0.0,
        "maintenance_rate": maintenance_rate if side == "SHORT" else config.maintenance_long_rate,
        "snapshot": snapshot,
    }
    return True, "Margin check passed.", details


def accrue_margin_costs(
    trades: pd.DataFrame,
    configs: dict[str, MarginConfig],
    account_column: str,
    now: datetime | None = None,
) -> pd.DataFrame:
    moment = now or _now()
    accounts = read_margin_accounts()
    for account_name, config in configs.items():
        account_id = str(account_name)
        match = accounts[accounts["account_id"].astype(str).eq(account_id)] if not accounts.empty else pd.DataFrame()
        if match.empty:
            reset_margin_accounts([account_id], config)
            accounts = read_margin_accounts()
            match = accounts[accounts["account_id"].astype(str).eq(account_id)]
        idx = match.index[-1]
        account = accounts.loc[idx]
        elapsed_seconds = max(0.0, (moment - _parse_time(account.get("last_accrual_at"))).total_seconds())
        if elapsed_seconds <= 0:
            continue
        snapshot = margin_snapshot(trades, account, config, account_name, account_column)
        year_fraction = elapsed_seconds / (360.0 * 86_400.0)
        interest = float(snapshot["margin_debit"]) * financing_rate_for_debit(float(snapshot["margin_debit"])) * year_fraction
        frame = ensure_margin_trade_columns(_account_trades(trades, account_name, account_column))
        shorts = frame[frame["status"].astype(str).eq("OPEN") & frame["side"].astype(str).eq("SHORT")]
        borrow_fee = 0.0
        for row in shorts.itertuples(index=False):
            market_value = abs(float(getattr(row, "quantity", 0) or 0) * float(getattr(row, "current_price", 0) or 0))
            borrow_fee += market_value * float(getattr(row, "borrow_rate", config.easy_borrow_rate) or config.easy_borrow_rate) * year_fraction
        accounts.loc[idx, "accrued_interest"] = float(account.get("accrued_interest", 0) or 0) + interest
        accounts.loc[idx, "accrued_borrow_fees"] = float(account.get("accrued_borrow_fees", 0) or 0) + borrow_fee
        accounts.loc[idx, "last_accrual_at"] = moment.isoformat(timespec="seconds")
    save_margin_accounts(accounts)
    return accounts


def append_margin_events(events: list[dict]) -> None:
    if not events:
        return
    path = paper_path(MARGIN_EVENT_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    incoming = pd.DataFrame(events)
    if path.exists():
        try:
            current = pd.read_csv(path)
            incoming = pd.concat([current, incoming], ignore_index=True, sort=False)
        except Exception:
            pass
    incoming.tail(10_000).to_csv(path, index=False)


def enforce_margin_calls(
    trades: pd.DataFrame,
    configs: dict[str, MarginConfig],
    account_column: str,
    now: datetime | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    moment = now or _now()
    out = ensure_margin_trade_columns(trades)
    accounts = read_margin_accounts()
    events: list[dict] = []
    for account_name, config in configs.items():
        match = accounts[accounts["account_id"].astype(str).eq(str(account_name))] if not accounts.empty else pd.DataFrame()
        if match.empty:
            continue
        account_idx = match.index[-1]
        account = accounts.loc[account_idx]
        snapshot = margin_snapshot(out, account, config, account_name, account_column)
        if not snapshot["margin_call"]:
            continue
        accounts.loc[account_idx, "margin_call_count"] = float(account.get("margin_call_count", 0) or 0) + 1
        account_mask = out[account_column].astype(str).eq(str(account_name)) if account_column in out.columns else pd.Series(True, index=out.index)
        candidates = out[account_mask & out["status"].astype(str).eq("OPEN")].copy()
        if candidates.empty:
            continue
        candidates["margin_relief"] = candidates.apply(
            lambda row: abs(float(row.get("quantity", 0) or 0) * float(row.get("current_price", 0) or 0))
            * max(float(row.get("maintenance_rate", config.maintenance_long_rate) or 0), config.maintenance_long_rate),
            axis=1,
        )
        candidates = candidates.sort_values(["unrealized_pnl", "margin_relief"], ascending=[True, False])
        liquidations = 0
        for idx, row in candidates.iterrows():
            current = margin_snapshot(out, accounts.loc[account_idx], config, account_name, account_column)
            if float(current["equity"]) >= float(current["maintenance_requirement"]) * config.liquidation_buffer:
                break
            price = float(row.get("current_price", row.get("entry_price", 0)) or 0)
            direction = 1 if str(row.get("side", "LONG")) == "LONG" else -1
            realized = (price - float(row.get("entry_price", 0) or 0)) * float(row.get("quantity", 0) or 0) * direction
            out.loc[idx, "status"] = "CLOSED"
            out.loc[idx, "closed_at"] = moment.isoformat(timespec="seconds")
            out.loc[idx, "exit_price"] = price
            out.loc[idx, "realized_pnl"] = float(row.get("realized_pnl", 0) or 0) + realized
            out.loc[idx, "unrealized_pnl"] = 0.0
            out.loc[idx, "exit_reason"] = "Automatic paper liquidation after maintenance margin deficit."
            liquidations += 1
            events.append(
                {
                    "created_at": moment.isoformat(timespec="seconds"),
                    "account_id": account_name,
                    "event": "FORCED_LIQUIDATION",
                    "symbol": row.get("symbol", ""),
                    "side": row.get("side", ""),
                    "quantity": row.get("quantity", 0),
                    "price": price,
                    "reason": "Maintenance margin deficit",
                }
            )
        accounts.loc[account_idx, "forced_liquidation_count"] = float(account.get("forced_liquidation_count", 0) or 0) + liquidations
    save_margin_accounts(accounts)
    append_margin_events(events)
    return out, events
