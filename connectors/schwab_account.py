from __future__ import annotations

import urllib.parse
from datetime import datetime, timedelta, timezone

import pandas as pd

from connectors.config import env
from connectors.schwab_auth import schwab_read_json


BASE = "https://api.schwabapi.com/trader/v1"


def account_hash() -> str:
    value = env("SCHWAB_ACCOUNT_HASH")
    if not value:
        raise RuntimeError("SCHWAB_ACCOUNT_HASH is not configured.")
    return value


def fetch_account_payload(fields: str = "positions") -> dict:
    url = f"{BASE}/accounts/{account_hash()}?" + urllib.parse.urlencode({"fields": fields})
    payload = schwab_read_json(url, "trading")
    if not isinstance(payload, dict):
        raise RuntimeError("Schwab account endpoint returned unexpected data.")
    return payload


def fetch_account_numbers() -> pd.DataFrame:
    payload = schwab_read_json(f"{BASE}/accounts/accountNumbers", "trading")
    if not isinstance(payload, list):
        return pd.DataFrame({"message": ["No account numbers returned."]})
    rows = []
    for item in payload:
        rows.append(
            {
                "account_number": item.get("accountNumber", ""),
                "hash_configured": item.get("hashValue") == env("SCHWAB_ACCOUNT_HASH"),
                "hash_value": item.get("hashValue", ""),
            }
        )
    return pd.DataFrame(rows)


def account_summary_frame() -> pd.DataFrame:
    payload = fetch_account_payload("positions")
    securities = payload.get("securitiesAccount", payload)
    balances = securities.get("currentBalances", {}) or {}
    initial = securities.get("initialBalances", {}) or {}
    projected = securities.get("projectedBalances", {}) or {}
    rows = []
    for source, block in [("current", balances), ("initial", initial), ("projected", projected)]:
        for key, value in block.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                rows.append({"section": source, "metric": key, "value": value})
    if not rows:
        rows.append({"section": "account", "metric": "status", "value": "Connected, but no balances returned."})
    return pd.DataFrame(rows)


def positions_frame() -> pd.DataFrame:
    payload = fetch_account_payload("positions")
    securities = payload.get("securitiesAccount", payload)
    positions = securities.get("positions", []) or []
    rows = []
    for pos in positions:
        instrument = pos.get("instrument", {}) or {}
        rows.append(
            {
                "symbol": instrument.get("symbol", ""),
                "description": instrument.get("description", ""),
                "asset_type": instrument.get("assetType", ""),
                "long_quantity": pos.get("longQuantity", 0),
                "short_quantity": pos.get("shortQuantity", 0),
                "average_price": pos.get("averagePrice", 0),
                "market_value": pos.get("marketValue", 0),
                "current_day_profit_loss": pos.get("currentDayProfitLoss", 0),
                "current_day_profit_loss_pct": pos.get("currentDayProfitLossPercentage", 0),
            }
        )
    if not rows:
        return pd.DataFrame({"message": ["No positions returned for this linked account."]})
    return pd.DataFrame(rows)


def orders_frame(days: int = 30) -> pd.DataFrame:
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=max(1, int(days)))
    params = {
        "fromEnteredTime": start.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "toEnteredTime": end.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "maxResults": 100,
    }
    url = f"{BASE}/accounts/{account_hash()}/orders?" + urllib.parse.urlencode(params)
    payload = schwab_read_json(url, "trading")
    if not isinstance(payload, list):
        return pd.DataFrame({"message": ["No orders returned."]})
    rows = []
    for order in payload:
        legs = order.get("orderLegCollection", []) or []
        leg_text = []
        for leg in legs:
            instrument = leg.get("instrument", {}) or {}
            leg_text.append(f"{leg.get('instruction', '')} {leg.get('quantity', '')} {instrument.get('symbol', '')}".strip())
        rows.append(
            {
                "order_id": order.get("orderId", ""),
                "entered_time": order.get("enteredTime", ""),
                "close_time": order.get("closeTime", ""),
                "status": order.get("status", ""),
                "order_type": order.get("orderType", ""),
                "duration": order.get("duration", ""),
                "price": order.get("price", ""),
                "quantity": order.get("quantity", ""),
                "filled_quantity": order.get("filledQuantity", ""),
                "legs": "; ".join(leg_text),
            }
        )
    if not rows:
        return pd.DataFrame({"message": ["No recent orders returned."]})
    return pd.DataFrame(rows)
