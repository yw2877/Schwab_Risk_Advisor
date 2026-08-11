from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd


ORDER_LOG = Path("data/order_log.csv")


@dataclass
class RiskLimits:
    paper_mode: bool = True
    allow_live_trading: bool = False
    max_order_value: float = 500.0
    max_quantity: int = 10
    require_confirmation: bool = True
    trade_whitelist: tuple[str, ...] = ("SCHW", "SPY", "QQQ")


@dataclass
class OrderDraft:
    draft_id: str
    created_at: str
    symbol: str
    action: str
    quantity: int
    order_type: str
    limit_price: float | None
    estimated_price: float
    estimated_value: float
    time_in_force: str
    confidence: float
    mode: str
    rationale: str
    risk_checks: list[str]
    blocked: bool


def make_order_draft(
    symbol: str,
    action: str,
    quantity: int,
    order_type: str,
    limit_price: float | None,
    last_price: float,
    confidence: float,
    risk_label: str,
    limits: RiskLimits,
) -> OrderDraft:
    symbol = symbol.upper()
    quantity = max(0, int(quantity))
    estimated_price = float(limit_price or last_price)
    estimated_value = estimated_price * quantity
    risk_checks: list[str] = []
    blocked = False

    if symbol not in limits.trade_whitelist:
        blocked = True
        risk_checks.append(f"Blocked: {symbol} is not in trade whitelist.")
    if quantity <= 0:
        blocked = True
        risk_checks.append("Blocked: quantity must be greater than zero.")
    if quantity > limits.max_quantity:
        blocked = True
        risk_checks.append(f"Blocked: quantity exceeds max_quantity={limits.max_quantity}.")
    if estimated_value > limits.max_order_value:
        blocked = True
        risk_checks.append(f"Blocked: estimated value exceeds max_order_value=${limits.max_order_value:.2f}.")
    if risk_label.lower() == "high":
        risk_checks.append("Caution: current risk mode is High.")
    if confidence < 0.55:
        risk_checks.append("Caution: model confidence is weak.")
    if not limits.allow_live_trading:
        risk_checks.append("Live trading disabled. This can only be submitted as paper trade.")
    if not risk_checks:
        risk_checks.append("All configured pre-trade checks passed.")

    mode = "paper" if limits.paper_mode or not limits.allow_live_trading else "live"
    rationale = (
        f"{action} draft generated from ensemble confidence {confidence:.1%}, "
        f"last price ${last_price:.2f}, risk mode {risk_label}."
    )
    return OrderDraft(
        draft_id=str(uuid4()),
        created_at=datetime.now().isoformat(timespec="seconds"),
        symbol=symbol,
        action=action,
        quantity=quantity,
        order_type=order_type,
        limit_price=limit_price,
        estimated_price=estimated_price,
        estimated_value=estimated_value,
        time_in_force="DAY",
        confidence=confidence,
        mode=mode,
        rationale=rationale,
        risk_checks=risk_checks,
        blocked=blocked,
    )


def draft_to_schwab_payload(draft: OrderDraft) -> dict:
    instruction = "BUY" if draft.action.upper() == "BUY" else "SELL"
    payload = {
        "orderType": draft.order_type.upper(),
        "session": "NORMAL",
        "duration": draft.time_in_force,
        "orderStrategyType": "SINGLE",
        "orderLegCollection": [
            {
                "instruction": instruction,
                "quantity": draft.quantity,
                "instrument": {"symbol": draft.symbol, "assetType": "EQUITY"},
            }
        ],
    }
    if draft.order_type.upper() == "LIMIT" and draft.limit_price is not None:
        payload["price"] = f"{draft.limit_price:.2f}"
    return payload


def append_order_log(draft: OrderDraft, status: str, broker_response: str = "") -> None:
    ORDER_LOG.parent.mkdir(parents=True, exist_ok=True)
    row = asdict(draft)
    row["risk_checks"] = " | ".join(draft.risk_checks)
    row["status"] = status
    row["broker_response"] = broker_response
    row["schwab_payload"] = json.dumps(draft_to_schwab_payload(draft), separators=(",", ":"))
    frame = pd.DataFrame([row])
    if ORDER_LOG.exists():
        frame.to_csv(ORDER_LOG, mode="a", index=False, header=False)
    else:
        frame.to_csv(ORDER_LOG, index=False)


def read_order_log() -> pd.DataFrame:
    if not ORDER_LOG.exists():
        return pd.DataFrame(columns=["created_at", "symbol", "action", "quantity", "status"])
    return pd.read_csv(ORDER_LOG)
