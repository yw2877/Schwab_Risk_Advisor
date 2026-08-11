from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

from connectors.config import configured, env
from connectors.schwab_auth import schwab_read_json
from connectors.realtime_market import regular_market_open
from engine.trading import OrderDraft, draft_to_schwab_payload


def trading_access_token() -> str:
    return env("SCHWAB_TRADING_ACCESS_TOKEN") or env("SCHWAB_ACCESS_TOKEN")


def schwab_trading_status() -> dict[str, str]:
    missing = [
        name
        for name, is_ready in [
            ("SCHWAB_TRADING_ACCESS_TOKEN", bool(trading_access_token())),
            ("SCHWAB_ACCOUNT_HASH", configured("SCHWAB_ACCOUNT_HASH")),
        ]
        if not is_ready
    ]
    if missing:
        return {"provider": "Schwab trading", "status": "not configured: " + ", ".join(missing)}
    if env("ALLOW_LIVE_TRADING", "false").lower() != "true":
        return {"provider": "Schwab trading", "status": "configured but live trading disabled"}
    return {"provider": "Schwab trading", "status": "ready for live submission"}


def schwab_link_readiness() -> list[dict[str, str]]:
    checks = [
        ("Market data app key", "SCHWAB_MARKET_DATA_APP_KEY", "Used for Schwab market data OAuth. Legacy SCHWAB_APP_KEY still works."),
        ("Market data app secret", "SCHWAB_MARKET_DATA_APP_SECRET", "Used for Schwab market data token exchange."),
        ("Market data access token", "SCHWAB_MARKET_DATA_ACCESS_TOKEN", "Generated after market data OAuth login."),
        ("Trading app key", "SCHWAB_TRADING_APP_KEY", "Used for account/trading OAuth."),
        ("Trading app secret", "SCHWAB_TRADING_APP_SECRET", "Used to exchange trading authorization code for tokens."),
        ("Redirect URI", "SCHWAB_REDIRECT_URI", "Must match the callback URL configured in Schwab developer portal."),
        ("Trading access token", "SCHWAB_TRADING_ACCESS_TOKEN", "Generated after trading OAuth login."),
        ("Trading refresh token", "SCHWAB_TRADING_REFRESH_TOKEN", "Generated after trading OAuth login and used to refresh access."),
        ("Account hash", "SCHWAB_ACCOUNT_HASH", "Needed for account-specific order endpoints."),
    ]
    rows = []
    for label, key, note in checks:
        rows.append(
            {
                "item": label,
                "env_key": key,
                "status": "configured" if configured(key) or (key == "SCHWAB_MARKET_DATA_APP_KEY" and configured("SCHWAB_APP_KEY")) or (key == "SCHWAB_MARKET_DATA_APP_SECRET" and configured("SCHWAB_APP_SECRET")) else "missing",
                "note": note,
            }
        )
    rows.append(
        {
            "item": "Live trading switch",
            "env_key": "ALLOW_LIVE_TRADING",
            "status": "enabled" if env("ALLOW_LIVE_TRADING", "false").lower() == "true" else "locked",
            "note": "Keep locked until OAuth, paper trading, and order routing are fully verified.",
        }
    )
    return rows


def place_equity_order(draft: OrderDraft) -> dict[str, str]:
    if env("ALLOW_LIVE_TRADING", "false").lower() != "true":
        raise RuntimeError("ALLOW_LIVE_TRADING is not true.")
    token = trading_access_token()
    account_hash = env("SCHWAB_ACCOUNT_HASH")
    if not token or not account_hash:
        raise RuntimeError("Schwab token/account hash is not configured.")

    validation = validate_live_order_context(draft, account_hash)

    url = f"https://api.schwabapi.com/trader/v1/accounts/{account_hash}/orders"
    payload = json.dumps(draft_to_schwab_payload(draft)).encode("utf-8")
    schwab_read_json(url, "trading", method="POST", data=payload, extra_headers={"Content-Type": "application/json"})
    return {
        "status": "submitted",
        "note": "Schwab accepted the request after a fresh quote, balance, and position validation. Check broker order status.",
        "quote_age_seconds": f"{validation['quote_age_seconds']:.3f}",
    }


def validate_live_order_context(draft: OrderDraft, account_hash: str | None = None) -> dict[str, float]:
    """Revalidate broker state immediately before a live order is submitted."""

    if not regular_market_open():
        raise RuntimeError("Live order blocked: regular US equity trading is not open.")
    account_hash = account_hash or env("SCHWAB_ACCOUNT_HASH")
    if not account_hash:
        raise RuntimeError("Live order blocked: Schwab account hash is missing.")

    quote_url = "https://api.schwabapi.com/marketdata/v1/quotes?" + urllib.parse.urlencode({"symbols": draft.symbol})
    quote_payload = schwab_read_json(quote_url, "market")
    quote_row = quote_payload.get(draft.symbol, {}) if isinstance(quote_payload, dict) else {}
    quote = quote_row.get("quote", {}) if isinstance(quote_row, dict) else {}
    price = _first_positive(quote.get("mark"), quote.get("lastPrice"), quote.get("askPrice"), quote.get("bidPrice"))
    event_ms = quote.get("quoteTime") or quote.get("tradeTime")
    if price is None or not event_ms:
        raise RuntimeError("Live order blocked: Schwab did not return a timestamped quote.")
    try:
        quote_age = max(0.0, time.time() - float(event_ms) / 1000.0)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Live order blocked: Schwab quote timestamp is invalid.") from exc
    max_age = max(1.0, float(env("LIVE_ORDER_MAX_QUOTE_AGE_SECONDS", "5") or 5))
    if quote_age > max_age:
        raise RuntimeError(f"Live order blocked: Schwab quote is stale ({quote_age:.2f}s old; maximum {max_age:.2f}s).")

    account_url = f"https://api.schwabapi.com/trader/v1/accounts/{account_hash}?fields=positions"
    account_payload = schwab_read_json(account_url, "trading")
    account = account_payload.get("securitiesAccount", {}) if isinstance(account_payload, dict) else {}
    balances = account.get("currentBalances", {}) if isinstance(account, dict) else {}
    buying_power = _first_positive(
        balances.get("buyingPower"),
        balances.get("availableFunds"),
        balances.get("cashAvailableForTrading"),
    )
    if buying_power is None:
        raise RuntimeError("Live order blocked: current Schwab buying power could not be verified.")

    current_quantity = 0.0
    for position in account.get("positions", []) or []:
        instrument = position.get("instrument", {}) if isinstance(position, dict) else {}
        if str(instrument.get("symbol") or "").upper() == draft.symbol.upper():
            current_quantity += float(position.get("longQuantity") or 0)
            current_quantity -= float(position.get("shortQuantity") or 0)

    if draft.action.upper() == "BUY" and float(price) * draft.quantity > buying_power:
        raise RuntimeError("Live order blocked: estimated order value exceeds current Schwab buying power.")
    if draft.action.upper() == "SELL" and draft.quantity > max(0.0, current_quantity):
        raise RuntimeError("Live order blocked: latest Schwab position is smaller than the requested sell quantity.")

    if draft.order_type.upper() == "MARKET" and draft.estimated_price > 0:
        deviation = abs(float(price) / float(draft.estimated_price) - 1.0)
        max_deviation = max(0.001, float(env("LIVE_ORDER_MAX_PRICE_DEVIATION_PCT", "0.02") or 0.02))
        if deviation > max_deviation:
            raise RuntimeError(
                f"Live order blocked: fresh Schwab quote moved {deviation:.2%} from the reviewed draft price. Generate a new draft."
            )
    return {
        "quote_price": float(price),
        "quote_age_seconds": float(quote_age),
        "buying_power": float(buying_power),
        "current_quantity": float(current_quantity),
    }


def _first_positive(*values) -> float | None:
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            return number
    return None
