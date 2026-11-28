from __future__ import annotations

import json
import math
import threading
import time
import urllib.parse
import urllib.error
import urllib.request
from uuid import uuid4
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from typing import Callable
from zoneinfo import ZoneInfo

from .config import configured, env
from .schwab_auth import profile_token, schwab_read_json


EASTERN = ZoneInfo("America/New_York")
REGULAR_STALE_SECONDS = 15.0
EXTENDED_STALE_SECONDS = 90.0


def regular_market_open(now: datetime | None = None) -> bool:
    current = now.astimezone(EASTERN) if now else datetime.now(EASTERN)
    minute = current.hour * 60 + current.minute
    return current.weekday() < 5 and 9 * 60 + 30 <= minute < 16 * 60


def _event_epoch_seconds(value: object) -> float:
    try:
        timestamp = float(value or 0)
    except (TypeError, ValueError):
        return 0.0
    if timestamp <= 0:
        return 0.0
    if timestamp > 1e17:
        return timestamp / 1_000_000_000.0
    if timestamp > 1e14:
        return timestamp / 1_000_000.0
    if timestamp > 1e11:
        return timestamp / 1_000.0
    return timestamp


@dataclass(frozen=True)
class MarketSnapshot:
    symbol: str
    price: float
    bid: float | None
    ask: float | None
    last_trade: float | None
    event_time: float
    received_time: float
    source: str
    event_type: str
    official_close: float | None = None
    sequence: int | None = None

    def age_seconds(self, now: float | None = None) -> float:
        reference = float(now if now is not None else time.time())
        timestamp = self.event_time or self.received_time
        return max(0.0, reference - timestamp)

    def state(self, now: float | None = None) -> str:
        threshold = REGULAR_STALE_SECONDS if regular_market_open() else EXTENDED_STALE_SECONDS
        return "LIVE" if self.age_seconds(now) <= threshold else "STALE"

    def to_dict(self, now: float | None = None) -> dict[str, object]:
        payload = asdict(self)
        payload["age_seconds"] = self.age_seconds(now)
        payload["state"] = self.state(now)
        payload["exchange_time"] = (
            datetime.fromtimestamp(self.event_time, EASTERN).strftime("%Y-%m-%d %H:%M:%S %Z")
            if self.event_time
            else "Unavailable"
        )
        payload["received_at"] = datetime.fromtimestamp(self.received_time, EASTERN).strftime(
            "%Y-%m-%d %H:%M:%S %Z"
        )
        return payload


def fetch_schwab_quote_rows(
    symbols: list[str] | set[str] | tuple[str, ...],
    batch_size: int = 500,
) -> tuple[list[dict[str, object]], list[str]]:
    """Fetch a normalized Schwab quote snapshot for a broad symbol universe.

    Schwab accepts many symbols in one quote request. Keeping this bulk path
    separate from the per-session market hub lets the background scanner cover
    the entire listed directory without subscribing every browser to every
    ticker or blocking the Shiny event loop.
    """
    clean_symbols = list(
        dict.fromkeys(
            str(symbol or "").strip().upper().replace("-", ".")
            for symbol in symbols
            if str(symbol or "").strip()
        )
    )
    if not clean_symbols:
        return [], []
    size = max(1, min(500, int(batch_size)))
    screened_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows: dict[str, dict[str, object]] = {
        symbol: {
            "symbol": symbol,
            "quote_available": False,
            "screen_status": "UNAVAILABLE",
            "screened_at": screened_at,
        }
        for symbol in clean_symbols
    }
    errors: list[str] = []
    for start in range(0, len(clean_symbols), size):
        batch = clean_symbols[start : start + size]
        url = "https://api.schwabapi.com/marketdata/v1/quotes?" + urllib.parse.urlencode(
            {"symbols": ",".join(batch)}
        )
        try:
            payload = schwab_read_json(url, "market")
        except Exception as exc:
            errors.append(f"symbols {start + 1}-{start + len(batch)}: {exc}")
            continue
        if not isinstance(payload, dict):
            errors.append(f"symbols {start + 1}-{start + len(batch)}: unexpected response")
            continue
        for ticker, item in payload.items():
            symbol = str(ticker or "").strip().upper()
            if symbol not in rows or not isinstance(item, dict):
                continue
            quote = item.get("quote", {}) if isinstance(item.get("quote"), dict) else {}
            reference = item.get("reference", {}) if isinstance(item.get("reference"), dict) else {}
            fundamental = item.get("fundamental", {}) if isinstance(item.get("fundamental"), dict) else {}
            bid = _positive_float(quote.get("bidPrice"))
            ask = _positive_float(quote.get("askPrice"))
            last_trade = _positive_float(quote.get("lastPrice"))
            mark = _positive_float(quote.get("mark"))
            close = _positive_float(quote.get("closePrice"))
            price = mark or last_trade or ((bid + ask) / 2.0 if bid and ask else None) or close
            volume = _nonnegative_float(quote.get("totalVolume"))
            avg_volume = _nonnegative_float(fundamental.get("avg10DaysVolume"))
            net_change_pct = _finite_float(quote.get("netPercentChange"))
            spread_pct = ((ask - bid) / price) if bid and ask and price else None
            quote_epoch = _event_epoch_seconds(quote.get("tradeTime") or quote.get("quoteTime"))
            rows[symbol] = {
                "symbol": symbol,
                "quote_available": bool(price),
                "screen_status": "AVAILABLE" if price else "UNAVAILABLE",
                "asset_main_type": str(item.get("assetMainType") or ""),
                "asset_sub_type": str(item.get("assetSubType") or ""),
                "description": str(reference.get("description") or ""),
                "exchange": str(reference.get("exchange") or ""),
                "exchange_name": str(reference.get("exchangeName") or ""),
                "is_shortable": bool(reference.get("isShortable", False)),
                "is_hard_to_borrow": bool(reference.get("isHardToBorrow", False)),
                "price": float(price) if price else None,
                "close_price": float(close) if close else None,
                "bid": float(bid) if bid else None,
                "ask": float(ask) if ask else None,
                "spread_pct": float(spread_pct) if spread_pct is not None else None,
                "net_percent_change": float(net_change_pct) if net_change_pct is not None else None,
                "total_volume": float(volume) if volume is not None else None,
                "avg_10d_volume": float(avg_volume) if avg_volume is not None else None,
                "dollar_volume": float(price * volume) if price and volume is not None else None,
                "quote_time": (
                    datetime.fromtimestamp(quote_epoch, timezone.utc).isoformat(timespec="seconds")
                    if quote_epoch
                    else ""
                ),
                "security_status": str(quote.get("securityStatus") or ""),
                "realtime": bool(item.get("realtime", False)),
                "screened_at": screened_at,
            }
    return list(rows.values()), errors


class MarketDataHub:
    """Process-wide quote fan-out for every Shiny session.

    The hub owns one upstream WebSocket and one controlled REST fallback loop.
    Browser sessions only subscribe to symbols and read the latest in-memory
    snapshot; they never open their own provider connection.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscriptions: dict[str, set[str]] = {}
        self._snapshots: dict[str, MarketSnapshot] = {}
        self._listeners: list[Callable[[MarketSnapshot], None]] = []
        self._version = 0
        self._started = False
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._ws = None
        self._ws_authenticated = False
        self._ws_connected = False
        self._ws_symbols: set[str] = set()
        self._stream_provider = ""
        self._schwab_stream_identity: dict[str, str] = {}
        self._stream_request_id = 0
        self._last_stream_event = 0.0
        self._last_stream_failure = ""
        self._fallback_failures = 0
        self._fallback_retry_at = 0.0
        self._reference_close_checked_at: dict[str, float] = {}
        self._reference_close_retry_at: dict[str, float] = {}
        self._status = {
            "mode": "idle",
            "connected": False,
            "message": "No symbols are subscribed yet.",
            "updated_at": time.time(),
        }

    @staticmethod
    def _normalize_symbols(symbols: list[str] | set[str] | tuple[str, ...]) -> set[str]:
        cleaned = set()
        for symbol in symbols:
            value = str(symbol or "").strip().upper().replace("-", ".")
            if value and len(value) <= 16:
                cleaned.add(value)
        return cleaned

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
        threading.Thread(target=self._stream_loop, name="market-websocket", daemon=True).start()
        threading.Thread(target=self._fallback_loop, name="market-rest-fallback", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def subscribe(self, client_id: str, symbols: list[str] | set[str] | tuple[str, ...]) -> None:
        clean = self._normalize_symbols(symbols)
        with self._lock:
            self._subscriptions[str(client_id)] = clean
        self.start()
        self._wake.set()
        self._sync_websocket_subscriptions()

    def unsubscribe(self, client_id: str) -> None:
        with self._lock:
            self._subscriptions.pop(str(client_id), None)
        self._wake.set()
        self._sync_websocket_subscriptions()

    def subscribed_symbols(self) -> set[str]:
        with self._lock:
            if not self._subscriptions:
                return set()
            return set().union(*self._subscriptions.values())

    def add_listener(self, listener: Callable[[MarketSnapshot], None]) -> None:
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def version(self) -> int:
        with self._lock:
            return self._version

    def status(self) -> dict[str, object]:
        with self._lock:
            status = dict(self._status)
            status.update(
                {
                    "subscribed_count": len(self.subscribed_symbols()),
                    "snapshot_count": len(self._snapshots),
                    "last_stream_event": self._last_stream_event,
                    "fallback_failures": self._fallback_failures,
                    "fallback_retry_in_seconds": max(0.0, self._fallback_retry_at - time.monotonic()),
                    "version": self._version,
                }
            )
            return status

    def snapshot(self, symbol: str, require_live: bool = False) -> MarketSnapshot | None:
        with self._lock:
            item = self._snapshots.get(str(symbol or "").upper())
            item = replace(item) if item else None
        if item and require_live and item.state() != "LIVE":
            return None
        return item

    def snapshots(self, symbols: list[str] | set[str] | tuple[str, ...], require_live: bool = False) -> dict[str, MarketSnapshot]:
        result: dict[str, MarketSnapshot] = {}
        for symbol in self._normalize_symbols(symbols):
            item = self.snapshot(symbol, require_live=require_live)
            if item:
                result[symbol] = item
        return result

    def prices(self, symbols: list[str] | set[str] | tuple[str, ...], require_live: bool = False) -> dict[str, float]:
        return {
            symbol: float(item.price)
            for symbol, item in self.snapshots(symbols, require_live=require_live).items()
            if math.isfinite(float(item.price)) and float(item.price) > 0
        }

    def reference_close(self, symbol: str, max_age_seconds: float = 900.0) -> tuple[float | None, str]:
        """Return the official previous close without replacing the live mark.

        Schwab's incremental stream does not repeat every reference field on
        every event. A single process-wide REST lookup fills that field and is
        then shared by every Shiny session.
        """
        clean = str(symbol or "").strip().upper()
        if not clean:
            return None, ""
        now = time.monotonic()
        with self._lock:
            current = self._snapshots.get(clean)
            checked_at = self._reference_close_checked_at.get(clean, 0.0)
            retry_at = self._reference_close_retry_at.get(clean, 0.0)
            if current and current.official_close is not None and (
                checked_at <= 0.0 or now - checked_at <= max(30.0, float(max_age_seconds))
            ):
                return float(current.official_close), current.source
            if now < retry_at:
                return (float(current.official_close), current.source) if current and current.official_close else (None, "")
            # Reserve the lookup so concurrent sessions do not make duplicate requests.
            self._reference_close_retry_at[clean] = now + 30.0

        try:
            rows = self._schwab_rest_snapshots([clean])
        except Exception:
            rows = []
        row = next((item for item in rows if item.symbol == clean and item.official_close is not None), None)
        if row is None:
            return None, ""

        with self._lock:
            current = self._snapshots.get(clean)
            merged = replace(current, official_close=row.official_close) if current else row
            self._snapshots[clean] = merged
            self._version += 1
            self._reference_close_checked_at[clean] = now
            self._reference_close_retry_at[clean] = now + max(30.0, float(max_age_seconds))
        return float(row.official_close), row.source

    def wait_for_live(self, symbols: list[str] | set[str] | tuple[str, ...], timeout: float = 3.0) -> dict[str, float]:
        clean = self._normalize_symbols(symbols)
        if not clean:
            return {}
        request_id = f"on-demand:{uuid4()}"
        self.subscribe(request_id, clean)
        try:
            deadline = time.monotonic() + max(0.0, float(timeout))
            while True:
                prices = self.prices(clean, require_live=True)
                if len(prices) == len(clean) or time.monotonic() >= deadline:
                    return prices
                self._wake.set()
                time.sleep(0.05)
        finally:
            self.unsubscribe(request_id)

    def ingest_event(self, event: dict[str, object], source: str = "Massive WebSocket") -> MarketSnapshot | None:
        event_type = str(event.get("ev") or "").upper()
        symbol = str(event.get("sym") or event.get("ticker") or "").upper()
        if event_type not in {"T", "Q", "A", "AM"} or not symbol:
            return None

        with self._lock:
            previous = self._snapshots.get(symbol)
        bid = _positive_float(event.get("bp")) if event_type == "Q" else previous.bid if previous else None
        ask = _positive_float(event.get("ap")) if event_type == "Q" else previous.ask if previous else None
        last_trade = _positive_float(event.get("p")) if event_type == "T" else previous.last_trade if previous else None
        official_close = _positive_float(event.get("official_close"))
        if official_close is None and previous:
            official_close = previous.official_close
        if event_type == "Q" and bid and ask:
            price = (bid + ask) / 2.0
        elif event_type in {"A", "AM"}:
            price = _positive_float(event.get("c"))
        else:
            price = last_trade
        if not price:
            price = previous.price if previous else None
        if not price:
            return None

        event_timestamp = event.get("t") or event.get("e") or event.get("s")
        snapshot = MarketSnapshot(
            symbol=symbol,
            price=float(price),
            bid=bid,
            ask=ask,
            last_trade=last_trade,
            event_time=_event_epoch_seconds(event_timestamp) or time.time(),
            received_time=time.time(),
            source=source,
            event_type=event_type,
            official_close=official_close,
            sequence=_optional_int(event.get("q")),
        )
        self._record_snapshot(snapshot, stream_event="WebSocket" in source)
        return snapshot

    def _record_snapshot(self, snapshot: MarketSnapshot, stream_event: bool = False) -> None:
        with self._lock:
            previous = self._snapshots.get(snapshot.symbol)
            if previous and previous.sequence and snapshot.sequence and snapshot.sequence < previous.sequence:
                return
            if previous and snapshot.official_close is None and previous.official_close is not None:
                snapshot = replace(snapshot, official_close=previous.official_close)
            self._snapshots[snapshot.symbol] = snapshot
            if snapshot.official_close is not None:
                self._reference_close_checked_at.setdefault(snapshot.symbol, time.monotonic())
            self._version += 1
            if stream_event:
                self._last_stream_event = snapshot.received_time
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(snapshot)
            except Exception:
                continue

    def _set_status(self, mode: str, connected: bool, message: str) -> None:
        with self._lock:
            self._status = {
                "mode": mode,
                "connected": bool(connected),
                "message": str(message),
                "updated_at": time.time(),
            }

    def _stream_loop(self) -> None:
        provider = env("REALTIME_MARKET_PROVIDER", "schwab").lower()
        self._stream_provider = provider
        if provider == "schwab":
            self._schwab_stream_loop()
            return
        if provider in {"massive", "polygon"}:
            self._massive_stream_loop()
            return
        self._set_status("rest-fallback", False, f"Unknown real-time provider '{provider}'; shared REST fallback is active.")

    def _massive_stream_loop(self) -> None:
        if env("ENABLE_REALTIME_WEBSOCKET", "true").lower() != "true":
            self._set_status("rest-fallback", False, "WebSocket is disabled by configuration.")
            return
        api_key = env("MASSIVE_API_KEY") or env("POLYGON_API_KEY")
        if not api_key:
            self._set_status("rest-fallback", False, "No Massive/Polygon API key is configured for WebSocket streaming.")
            return
        try:
            import websocket
        except Exception as exc:
            self._set_status("rest-fallback", False, f"websocket-client is unavailable: {exc}")
            return

        url = env("MASSIVE_WS_URL", "wss://socket.massive.com/stocks")
        retry = 2.0
        while not self._stop.is_set():
            if not self.subscribed_symbols():
                self._wake.wait(5.0)
                self._wake.clear()
                continue

            def on_open(ws):
                self._ws_connected = True
                self._ws_authenticated = False
                self._set_status("websocket-authenticating", True, "Connected; authenticating market stream.")
                ws.send(json.dumps({"action": "auth", "params": api_key}))

            def on_message(ws, message):
                try:
                    payload = json.loads(message)
                except Exception:
                    return
                events = payload if isinstance(payload, list) else [payload]
                for event in events:
                    if not isinstance(event, dict):
                        continue
                    if str(event.get("ev") or "").lower() == "status":
                        status = str(event.get("status") or "").lower()
                        detail = str(event.get("message") or status)
                        if status == "auth_success":
                            self._ws_authenticated = True
                            self._set_status("websocket", True, "Authenticated and streaming subscribed market symbols.")
                            self._sync_websocket_subscriptions(force=True)
                        elif status in {"auth_failed", "error"}:
                            self._ws_authenticated = False
                            self._last_stream_failure = f"WebSocket provider rejected the stream: {detail}"
                            self._set_status("rest-fallback", False, self._last_stream_failure)
                        continue
                    self.ingest_event(event, source="Massive WebSocket")

            def on_error(_ws, error):
                if "rejected the stream" not in self._last_stream_failure:
                    self._last_stream_failure = f"WebSocket error; shared REST fallback is active: {error}"
                self._set_status("rest-fallback", False, self._last_stream_failure)

            def on_close(_ws, _code, reason):
                self._ws_connected = False
                self._ws_authenticated = False
                self._ws_symbols = set()
                detail = self._last_stream_failure or f"WebSocket disconnected; shared REST fallback is active: {reason or 'connection closed'}"
                self._set_status("rest-fallback", False, detail)

            self._ws = websocket.WebSocketApp(
                url,
                on_open=on_open,
                on_message=on_message,
                on_error=on_error,
                on_close=on_close,
            )
            try:
                self._ws.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as exc:
                self._set_status("rest-fallback", False, f"WebSocket connection failed: {exc}")
            if "rejected the stream" in self._last_stream_failure:
                retry = max(retry, 300.0)
            if self._stop.wait(retry):
                break
            retry = min(30.0, retry * 1.7)

    def _schwab_stream_preferences(self) -> tuple[dict[str, object], str]:
        preferred = env("SCHWAB_STREAM_PROFILE", "trading").lower()
        profiles = [preferred] + [profile for profile in ("trading", "market") if profile != preferred]
        errors = []
        url = "https://api.schwabapi.com/trader/v1/userPreference"
        for profile in profiles:
            try:
                payload = schwab_read_json(url, profile)
                streamers = payload.get("streamerInfo", []) if isinstance(payload, dict) else []
                if streamers and streamers[0].get("streamerSocketUrl"):
                    return streamers[0], profile
                errors.append(f"{profile}: Schwab returned no streamerInfo")
            except Exception as exc:
                errors.append(f"{profile}: {exc}")
        raise RuntimeError(" | ".join(errors))

    def _schwab_stream_loop(self) -> None:
        if env("ENABLE_REALTIME_WEBSOCKET", "true").lower() != "true":
            self._set_status("schwab-rest", False, "Schwab WebSocket is disabled; shared Schwab REST polling is active.")
            return
        try:
            import websocket
        except Exception as exc:
            self._set_status("schwab-rest", False, f"websocket-client is unavailable: {exc}")
            return

        retry = 2.0
        while not self._stop.is_set():
            if not self.subscribed_symbols():
                self._wake.wait(5.0)
                self._wake.clear()
                continue
            try:
                stream_info, profile = self._schwab_stream_preferences()
                access_token = profile_token(profile)
                if not access_token:
                    raise RuntimeError(f"Schwab {profile} access token is unavailable after preference lookup.")
                self._schwab_stream_identity = {
                    "customer_id": str(stream_info.get("schwabClientCustomerId") or ""),
                    "correl_id": str(stream_info.get("schwabClientCorrelId") or ""),
                    "channel": str(stream_info.get("schwabClientChannel") or ""),
                    "function_id": str(stream_info.get("schwabClientFunctionId") or ""),
                    "access_token": access_token,
                }
                url = str(stream_info.get("streamerSocketUrl") or "")
                if not url or not all(self._schwab_stream_identity.values()):
                    raise RuntimeError("Schwab streamer preferences are incomplete.")
            except Exception as exc:
                self._last_stream_failure = f"Schwab stream setup failed: {exc}"
                self._set_status("schwab-rest", False, self._last_stream_failure)
                if self._stop.wait(min(300.0, retry)):
                    break
                retry = min(300.0, retry * 2.0)
                continue

            def on_open(ws):
                self._ws_connected = True
                self._ws_authenticated = False
                self._set_status("schwab-websocket-authenticating", True, "Connected to Schwab; authenticating shared market stream.")
                self._send_schwab_request(
                    ws,
                    "ADMIN",
                    "LOGIN",
                    {
                        "Authorization": self._schwab_stream_identity["access_token"],
                        "SchwabClientChannel": self._schwab_stream_identity["channel"],
                        "SchwabClientFunctionId": self._schwab_stream_identity["function_id"],
                    },
                )

            def on_message(ws, message):
                try:
                    payload = json.loads(message)
                except Exception:
                    return
                for response in payload.get("response", []) if isinstance(payload, dict) else []:
                    service = str(response.get("service") or "")
                    command = str(response.get("command") or "")
                    content = response.get("content") or {}
                    code = _optional_int(content.get("code"))
                    detail = str(content.get("msg") or "")
                    if service == "ADMIN" and command == "LOGIN" and code == 0:
                        self._ws_authenticated = True
                        self._last_stream_failure = ""
                        self._set_status("schwab-websocket", True, "Authenticated and streaming shared Schwab equity quotes.")
                        self._sync_websocket_subscriptions(force=True)
                    elif code not in {None, 0}:
                        self._last_stream_failure = f"Schwab stream rejected {service}/{command}: {detail or code}"
                        self._set_status("schwab-rest", False, self._last_stream_failure)
                self._ingest_schwab_stream_payload(payload)

            def on_error(_ws, error):
                self._last_stream_failure = f"Schwab WebSocket error; shared Schwab REST fallback is active: {error}"
                self._set_status("schwab-rest", False, self._last_stream_failure)

            def on_close(_ws, _code, reason):
                self._ws_connected = False
                self._ws_authenticated = False
                self._ws_symbols = set()
                detail = self._last_stream_failure or f"Schwab WebSocket disconnected: {reason or 'connection closed'}"
                self._set_status("schwab-rest", False, detail)

            self._ws = websocket.WebSocketApp(
                url,
                on_open=on_open,
                on_message=on_message,
                on_error=on_error,
                on_close=on_close,
            )
            try:
                self._ws.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as exc:
                self._set_status("schwab-rest", False, f"Schwab WebSocket connection failed: {exc}")
            if self._stop.wait(retry):
                break
            retry = min(300.0, retry * 2.0)

    def _send_schwab_request(self, ws, service: str, command: str, parameters: dict[str, object]) -> None:
        with self._lock:
            request_id = self._stream_request_id
            self._stream_request_id += 1
        request = {
            "service": service,
            "requestid": str(request_id),
            "command": command,
            "SchwabClientCustomerId": self._schwab_stream_identity.get("customer_id", ""),
            "SchwabClientCorrelId": self._schwab_stream_identity.get("correl_id", ""),
            "parameters": parameters,
        }
        ws.send(json.dumps({"requests": [request]}))

    def _ingest_schwab_stream_payload(self, payload: object) -> int:
        if not isinstance(payload, dict):
            return 0
        ingested = 0
        for block in payload.get("data", []) or []:
            if str(block.get("service") or "") != "LEVELONE_EQUITIES":
                continue
            block_time = block.get("timestamp")
            for item in block.get("content", []) or []:
                if not isinstance(item, dict):
                    continue
                symbol = str(item.get("key") or item.get("0") or "").upper()
                bid = _positive_float(item.get("1"))
                ask = _positive_float(item.get("2"))
                last = _positive_float(item.get("3")) or _positive_float(item.get("29")) or _positive_float(item.get("33"))
                official_close = _positive_float(item.get("15"))
                quote_time = item.get("34")
                trade_time = item.get("35") or item.get("36")
                if bid and ask:
                    event = {
                        "ev": "Q",
                        "sym": symbol,
                        "bp": bid,
                        "ap": ask,
                        "official_close": official_close,
                        "t": quote_time or block_time,
                    }
                elif last:
                    event = {
                        "ev": "T",
                        "sym": symbol,
                        "p": last,
                        "official_close": official_close,
                        "t": trade_time or block_time,
                    }
                else:
                    continue
                if self.ingest_event(event, source="Schwab WebSocket"):
                    ingested += 1
        return ingested

    def _sync_websocket_subscriptions(self, force: bool = False) -> None:
        ws = self._ws
        if not ws or not self._ws_connected or not self._ws_authenticated:
            return
        desired = self.subscribed_symbols()
        current = set() if force else set(self._ws_symbols)
        if self._stream_provider == "schwab":
            if desired == current and not force:
                return
            try:
                if desired:
                    self._send_schwab_request(
                        ws,
                        "LEVELONE_EQUITIES",
                        "SUBS",
                        {
                            "keys": ",".join(sorted(desired)),
                            "fields": "0,1,2,3,15,27,28,29,32,33,34,35,36",
                        },
                    )
                elif current:
                    self._send_schwab_request(
                        ws,
                        "LEVELONE_EQUITIES",
                        "UNSUBS",
                        {"keys": ",".join(sorted(current))},
                    )
                self._ws_symbols = desired
            except Exception as exc:
                self._set_status("schwab-rest", False, f"Could not update Schwab stream subscriptions: {exc}")
            return
        removed = current - desired
        added = desired - current
        try:
            if removed:
                params = ",".join(prefix + symbol for symbol in sorted(removed) for prefix in ("Q.", "T.", "A."))
                ws.send(json.dumps({"action": "unsubscribe", "params": params}))
            if added:
                params = ",".join(prefix + symbol for symbol in sorted(added) for prefix in ("Q.", "T.", "A."))
                ws.send(json.dumps({"action": "subscribe", "params": params}))
            self._ws_symbols = desired
        except Exception as exc:
            self._set_status("rest-fallback", False, f"Could not update WebSocket subscriptions: {exc}")

    def _fallback_loop(self) -> None:
        while not self._stop.is_set():
            symbols = sorted(self.subscribed_symbols())
            if not symbols:
                self._wake.wait(5.0)
                self._wake.clear()
                continue
            stream_healthy = self._ws_authenticated and self._ws_connected
            if not stream_healthy:
                now = time.monotonic()
                if now < self._fallback_retry_at:
                    self._wake.wait(min(1.0, self._fallback_retry_at - now))
                    self._wake.clear()
                    continue
                error_messages = []
                snapshots: list[MarketSnapshot] = []
                provider = env("REALTIME_MARKET_PROVIDER", "schwab").lower()
                if provider == "schwab":
                    try:
                        snapshots = self._schwab_rest_snapshots(symbols)
                    except Exception as exc:
                        error_messages.append(f"Schwab REST: {exc}")
                    if not snapshots and env("ENABLE_MASSIVE_FALLBACK", "false").lower() == "true":
                        try:
                            snapshots = self._massive_rest_snapshots(symbols)
                        except Exception as exc:
                            error_messages.append(f"Massive REST: {exc}")
                else:
                    try:
                        snapshots = self._massive_rest_snapshots(symbols)
                    except Exception as exc:
                        error_messages.append(f"Massive REST: {exc}")
                    if not snapshots:
                        try:
                            snapshots = self._schwab_rest_snapshots(symbols)
                        except Exception as exc:
                            error_messages.append(f"Schwab REST: {exc}")
                if snapshots:
                    for snapshot in snapshots:
                        self._record_snapshot(snapshot)
                    self._fallback_failures = 0
                    self._fallback_retry_at = time.monotonic() + (1.0 if regular_market_open() else 30.0)
                    source_name = snapshots[0].source if snapshots else "REST"
                    self._set_status("schwab-rest" if "Schwab" in source_name else "rest-fallback", True, f"Shared {source_name} is serving the latest available snapshots.")
                else:
                    self._fallback_failures += 1
                    base_delay = 1.0 if regular_market_open() else 30.0
                    retry_delay = min(300.0, base_delay * (2 ** min(self._fallback_failures - 1, 8)))
                    self._fallback_retry_at = time.monotonic() + retry_delay
                    detail = " | ".join(error_messages)[:620] or "No configured fallback provider returned a snapshot."
                    self._set_status(
                        "offline",
                        False,
                        f"{detail} | Automatic retry in {retry_delay:.0f}s; P&L remains frozen.",
                    )
            interval = max(0.25, self._fallback_retry_at - time.monotonic()) if not stream_healthy else 1.0
            interval = min(interval, 30.0)
            self._wake.wait(interval)
            self._wake.clear()

    def _massive_rest_snapshots(self, symbols: list[str]) -> list[MarketSnapshot]:
        api_key = env("MASSIVE_API_KEY") or env("POLYGON_API_KEY")
        if not api_key:
            return []
        base = env("MASSIVE_REST_BASE", "https://api.polygon.io")
        results: list[MarketSnapshot] = []
        for start in range(0, len(symbols), 50):
            batch = symbols[start : start + 50]
            url = base.rstrip("/") + "/v2/snapshot/locale/us/markets/stocks/tickers?" + urllib.parse.urlencode(
                {"tickers": ",".join(batch), "apiKey": api_key}
            )
            request = urllib.request.Request(url, headers={"User-Agent": "AI-Market-Advisor/1.0"})
            try:
                with urllib.request.urlopen(request, timeout=8) as response:
                    payload = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"HTTP {exc.code}: {detail[:500]}") from exc
            rows = payload.get("tickers", []) if isinstance(payload, dict) else []
            for row in rows:
                ticker = str(row.get("ticker") or "").upper()
                trade = row.get("lastTrade") or {}
                quote = row.get("lastQuote") or {}
                day = row.get("day") or {}
                previous = row.get("prevDay") or {}
                last_trade = _positive_float(trade.get("p"))
                bid = _positive_float(quote.get("P") or quote.get("bp"))
                ask = _positive_float(quote.get("p") or quote.get("ap"))
                price = (bid + ask) / 2.0 if bid and ask else last_trade or _positive_float(day.get("c")) or _positive_float(previous.get("c"))
                if not ticker or not price:
                    continue
                event_time = _event_epoch_seconds(trade.get("t") or quote.get("t") or row.get("updated")) or time.time()
                results.append(
                    MarketSnapshot(
                        symbol=ticker,
                        price=float(price),
                        bid=bid,
                        ask=ask,
                        last_trade=last_trade,
                        event_time=event_time,
                        received_time=time.time(),
                        source="Massive REST fallback",
                        event_type="SNAPSHOT",
                        official_close=_positive_float(previous.get("c")),
                    )
                )
        return results

    def _schwab_rest_snapshots(self, symbols: list[str]) -> list[MarketSnapshot]:
        if not (configured("SCHWAB_MARKET_DATA_ACCESS_TOKEN") or configured("SCHWAB_ACCESS_TOKEN")):
            return []
        results: list[MarketSnapshot] = []
        for start in range(0, len(symbols), 100):
            batch = symbols[start : start + 100]
            url = "https://api.schwabapi.com/marketdata/v1/quotes?" + urllib.parse.urlencode({"symbols": ",".join(batch)})
            payload = schwab_read_json(url, "market")
            if not isinstance(payload, dict):
                continue
            for ticker, row in payload.items():
                quote = row.get("quote", {}) if isinstance(row, dict) else {}
                bid = _positive_float(quote.get("bidPrice"))
                ask = _positive_float(quote.get("askPrice"))
                last_trade = _positive_float(quote.get("lastPrice"))
                price = (bid + ask) / 2.0 if bid and ask else last_trade or _positive_float(quote.get("mark")) or _positive_float(quote.get("closePrice"))
                if not price:
                    continue
                event_time = _event_epoch_seconds(quote.get("tradeTime") or quote.get("quoteTime")) or time.time()
                results.append(
                    MarketSnapshot(
                        symbol=str(ticker).upper(),
                        price=float(price),
                        bid=bid,
                        ask=ask,
                        last_trade=last_trade,
                        event_time=event_time,
                        received_time=time.time(),
                        source="Schwab REST fallback",
                        event_type="SNAPSHOT",
                        official_close=_positive_float(quote.get("closePrice")),
                    )
                )
        return results


def _positive_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _nonnegative_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _finite_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _optional_int(value: object) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


_HUB: MarketDataHub | None = None
_HUB_LOCK = threading.Lock()


def get_market_data_hub() -> MarketDataHub:
    global _HUB
    with _HUB_LOCK:
        if _HUB is None:
            _HUB = MarketDataHub()
        return _HUB
