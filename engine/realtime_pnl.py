from __future__ import annotations

import csv
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from connectors.realtime_market import MarketDataHub, MarketSnapshot, get_market_data_hub, regular_market_open


PERSISTED_HISTORY = Path("data/realtime_pnl_history.csv")


@dataclass(frozen=True)
class RealtimePosition:
    book: str
    symbol: str
    side: str
    quantity: float
    entry_price: float
    realized_pnl: float = 0.0


class RealtimePnLTracker:
    """Marks registered paper books immediately when a fresh quote event arrives."""

    def __init__(self, hub: MarketDataHub, history_file: Path = PERSISTED_HISTORY) -> None:
        self._hub = hub
        self._history_file = history_file
        self._lock = threading.RLock()
        self._positions: dict[str, dict[str, list[RealtimePosition]]] = {"ai": {}, "manual": {}}
        self._prices: dict[str, float] = {}
        self._history: dict[tuple[str, str], list[tuple[float, float]]] = {}
        self._latest: dict[tuple[str, str], float] = {}
        self._last_written: dict[tuple[str, str], tuple[float, float]] = {}
        self._queue: queue.Queue[dict[str, object]] = queue.Queue(maxsize=20_000)
        self._writer_started = False
        self._hub.add_listener(self._on_market_event)
        self._load_history()

    def _start_writer(self) -> None:
        with self._lock:
            if self._writer_started:
                return
            self._writer_started = True
        threading.Thread(target=self._writer_loop, name="pnl-history-writer", daemon=True).start()

    def replace_ai_positions(self, trades: pd.DataFrame, reset_history: bool = False) -> None:
        self._replace_positions("ai", trades, "portfolio", reset_history)

    def replace_manual_positions(self, trades: pd.DataFrame, reset_history: bool = False, *, owner_id: str | None = None) -> None:
        frame = trades.copy()
        if not frame.empty and "account" not in frame.columns:
            frame["account"] = "Manual Paper Account"
        scope = f"manual:{owner_id}" if owner_id else "manual"
        self._replace_positions(scope, frame, "account", reset_history)

    def _replace_positions(self, scope: str, trades: pd.DataFrame, book_column: str, reset_history: bool) -> None:
        books: dict[str, list[RealtimePosition]] = {}
        if not trades.empty:
            frame = trades.copy()
            if "status" in frame.columns:
                frame = frame[frame["status"].fillna("").astype(str).str.upper().eq("OPEN")]
            for row in frame.to_dict("records"):
                default_book = "AI Portfolio" if scope == "ai" else "Manual Paper Account"
                book = str(row.get(book_column) or default_book)
                symbol = str(row.get("symbol") or "").upper()
                try:
                    quantity = float(row.get("quantity") or 0)
                    entry_price = float(row.get("entry_price") or 0)
                    realized = float(row.get("realized_pnl") or 0)
                except (TypeError, ValueError):
                    continue
                if not symbol or quantity <= 0 or entry_price <= 0:
                    continue
                books.setdefault(book, []).append(
                    RealtimePosition(
                        book=book,
                        symbol=symbol,
                        side=str(row.get("side") or "LONG").upper(),
                        quantity=quantity,
                        entry_price=entry_price,
                        realized_pnl=realized,
                    )
                )
        timestamp = time.time()
        with self._lock:
            self._positions[scope] = books
            if reset_history:
                for key in [key for key in self._history if key[0] == scope]:
                    self._history.pop(key, None)
                    self._latest.pop(key, None)
                    self._last_written.pop(key, None)
            for book in books:
                key = (scope, book)
                if reset_history or key not in self._history:
                    self._history[key] = [(timestamp, 0.0)]
                    self._latest[key] = 0.0
                    self._enqueue_history(scope, book, timestamp, 0.0, "BUILD", "Build entry")
        subscribed = {position.symbol for positions in books.values() for position in positions}
        if subscribed:
            self._hub.subscribe(f"pnl:{scope}", subscribed)
        else:
            self._hub.unsubscribe(f"pnl:{scope}")

    def prices(self, symbols: list[str] | set[str], require_live: bool = True) -> dict[str, float]:
        with self._lock:
            known = {symbol: self._prices[symbol] for symbol in symbols if symbol in self._prices}
        if require_live:
            snapshots = self._hub.snapshots(list(known), require_live=True)
            return {symbol: known[symbol] for symbol in known if symbol in snapshots}
        return known

    def latest(self, scope: str, book: str) -> float:
        with self._lock:
            return float(self._latest.get((scope, book), 0.0))

    def history(self, scope: str, book: str, limit: int = 600) -> list[tuple[float, float]]:
        with self._lock:
            return list(self._history.get((scope, book), []))[-max(2, int(limit)) :]

    def data_frame(self, scope: str | None = None) -> pd.DataFrame:
        rows = []
        with self._lock:
            for (item_scope, book), history in self._history.items():
                if scope and item_scope != scope:
                    continue
                for timestamp, pnl in history:
                    rows.append({"scope": item_scope, "book": book, "timestamp": timestamp, "pnl": pnl})
        return pd.DataFrame(rows)

    def _on_market_event(self, snapshot: MarketSnapshot) -> None:
        if snapshot.state() != "LIVE" or not regular_market_open():
            return
        with self._lock:
            self._prices[snapshot.symbol] = float(snapshot.price)
            affected: list[tuple[str, str]] = []
            for scope, books in self._positions.items():
                for book, positions in books.items():
                    if any(position.symbol == snapshot.symbol for position in positions):
                        affected.append((scope, book))
            for scope, book in affected:
                pnl = self._calculate_book_pnl(self._positions[scope][book])
                self._record(scope, book, pnl, snapshot)

    def _calculate_book_pnl(self, positions: list[RealtimePosition]) -> float:
        total = 0.0
        for position in positions:
            price = self._prices.get(position.symbol)
            if price is None:
                continue
            direction = -1.0 if position.side == "SHORT" else 1.0
            total += (float(price) - position.entry_price) * position.quantity * direction
            total += position.realized_pnl
        return float(total)

    def _record(self, scope: str, book: str, pnl: float, snapshot: MarketSnapshot) -> None:
        timestamp = snapshot.received_time
        key = (scope, book)
        history = self._history.setdefault(key, [])
        previous = history[-1] if history else None
        if previous and abs(previous[1] - pnl) < 0.005:
            return
        history.append((timestamp, pnl))
        del history[:-3600]
        self._latest[key] = pnl
        last_timestamp, last_value = self._last_written.get(key, (0.0, float("nan")))
        if timestamp - last_timestamp >= 0.25 or abs(last_value - pnl) >= 0.01:
            self._last_written[key] = (timestamp, pnl)
            self._enqueue_history(scope, book, timestamp, pnl, snapshot.symbol, snapshot.source)

    def _enqueue_history(self, scope: str, book: str, timestamp: float, pnl: float, trigger_symbol: str, source: str) -> None:
        self._start_writer()
        row = {
            "timestamp": timestamp,
            "scope": scope,
            "book": book,
            "pnl": round(float(pnl), 6),
            "trigger_symbol": trigger_symbol,
            "source": source,
        }
        try:
            self._queue.put_nowait(row)
        except queue.Full:
            pass

    def _writer_loop(self) -> None:
        while True:
            first = self._queue.get()
            rows = [first]
            deadline = time.monotonic() + 0.75
            while len(rows) < 500 and time.monotonic() < deadline:
                try:
                    rows.append(self._queue.get(timeout=max(0.01, deadline - time.monotonic())))
                except queue.Empty:
                    break
            self._history_file.parent.mkdir(parents=True, exist_ok=True)
            exists = self._history_file.exists()
            with self._history_file.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["timestamp", "scope", "book", "pnl", "trigger_symbol", "source"])
                if not exists:
                    writer.writeheader()
                writer.writerows(rows)

    def _load_history(self) -> None:
        if not self._history_file.exists():
            return
        try:
            frame = pd.read_csv(self._history_file).tail(20_000)
        except Exception:
            return
        required = {"timestamp", "scope", "book", "pnl"}
        if not required.issubset(frame.columns):
            return
        for row in frame.itertuples(index=False):
            try:
                key = (str(row.scope), str(row.book))
                item = (float(row.timestamp), float(row.pnl))
            except (TypeError, ValueError):
                continue
            self._history.setdefault(key, []).append(item)
            self._latest[key] = item[1]
        for key in self._history:
            self._history[key] = self._history[key][-3600:]


_TRACKER: RealtimePnLTracker | None = None
_TRACKER_LOCK = threading.Lock()


def get_realtime_pnl_tracker(hub: MarketDataHub | None = None) -> RealtimePnLTracker:
    global _TRACKER
    with _TRACKER_LOCK:
        if _TRACKER is None:
            _TRACKER = RealtimePnLTracker(hub or get_market_data_hub())
        return _TRACKER
