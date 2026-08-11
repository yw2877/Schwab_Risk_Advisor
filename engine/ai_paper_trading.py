from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd


TRADE_FILE = Path("data/ai_paper_trades.csv")


AGENTS = [
    "Trend Agent",
    "Mean Reversion Agent",
    "Breakout Agent",
    "Momentum Agent",
    "News Sentiment Agent",
    "Event Risk Agent",
    "Volatility Risk Agent",
    "Meta Ensemble Agent",
]


@dataclass
class AgentSignal:
    strategy: str
    action: str
    target_position: str
    confidence: float
    reason: str
    risk_note: str
    inputs_used: str


def _empty_trade_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "trade_id",
            "strategy",
            "symbol",
            "side",
            "quantity",
            "entry_time",
            "entry_price",
            "current_price",
            "exit_time",
            "exit_price",
            "status",
            "unrealized_pnl",
            "realized_pnl",
            "return_pct",
            "confidence",
            "entry_reason",
            "exit_reason",
        ]
    )


def _latest(features: pd.DataFrame) -> pd.Series:
    clean = features.dropna()
    if clean.empty:
        raise ValueError("No usable feature rows.")
    return clean.tail(1).iloc[0]


def _signal(
    strategy: str,
    action: str,
    target_position: str,
    confidence: float,
    reason: str,
    risk_note: str,
    inputs_used: str,
) -> AgentSignal:
    return AgentSignal(
        strategy=strategy,
        action=action,
        target_position=target_position,
        confidence=round(float(max(0.0, min(0.95, confidence))), 3),
        reason=reason,
        risk_note=risk_note,
        inputs_used=inputs_used,
    )


def generate_strategy_signals(
    features: pd.DataFrame,
    news_score: float,
    ensemble_probability: float,
) -> pd.DataFrame:
    clean = features.dropna().copy()
    if len(clean) < 60:
        return pd.DataFrame(
            [
                _signal(
                    agent,
                    "HOLD",
                    "FLAT",
                    0.5,
                    "Not enough market history yet.",
                    "Wait for more bars before trusting the agent.",
                    "market history",
                ).__dict__
                for agent in AGENTS
            ]
        )

    last = clean.tail(1).iloc[0]
    close = float(last["Close"])
    ma10 = float(last["ma_10"])
    ma20 = float(last["ma_20"])
    ma50 = float(last["ma_50"])
    rsi = float(last["rsi_14"])
    vol = float(last["vol_20"])
    ret_5 = float(last["ret_5d"])
    volume_z = float(last["volume_z"])
    macd_hist = float(last.get("macd_hist", 0))
    bb_percent_b = float(last.get("bb_percent_b", 0.5))
    atr_pct = float(last.get("atr_pct", 0.03))
    vwap_gap = float(last.get("vwap_gap", 0))
    stoch_k = float(last.get("stoch_k", 50))
    adx = float(last.get("adx_14", 0))
    high_20 = float(clean["High"].rolling(20).max().shift(1).tail(1).iloc[0])
    low_20 = float(clean["Low"].rolling(20).min().shift(1).tail(1).iloc[0])
    ret_20 = float(close / clean["Close"].shift(20).tail(1).iloc[0] - 1)

    signals: list[AgentSignal] = []

    if ma10 > ma20 > ma50 and macd_hist > 0 and vwap_gap > 0:
        signals.append(_signal("Trend Agent", "OPEN_LONG", "LONG", 0.60 + abs((ma10 / ma20) - 1) * 8 + min(0.06, adx / 600), "MA trend stack, MACD, and VWAP are bullish.", "Trend agents can lose money in choppy markets.", "MA10, MA20, MA50, MACD, VWAP, ADX"))
    elif ma10 < ma20 < ma50 and macd_hist < 0 and vwap_gap < 0:
        signals.append(_signal("Trend Agent", "OPEN_SHORT", "SHORT", 0.60 + abs((ma10 / ma20) - 1) * 8 + min(0.06, adx / 600), "MA trend stack, MACD, and VWAP are bearish.", "Shorting requires margin and borrow availability in live trading.", "MA10, MA20, MA50, MACD, VWAP, ADX"))
    else:
        signals.append(_signal("Trend Agent", "HOLD", "FLAT", 0.52, "Trend indicators are mixed.", "No clean trend regime.", "MA10, MA20, MA50, MACD, VWAP"))

    if rsi < 32 and bb_percent_b <= 0.25 and stoch_k <= 25:
        signals.append(_signal("Mean Reversion Agent", "OPEN_LONG", "LONG", 0.62 + (32 - rsi) / 100, "RSI, Bollinger %B, and stochastic show oversold conditions.", "Oversold can persist in strong downtrends.", "RSI, Bollinger %B, Stochastic"))
    elif rsi > 68 and bb_percent_b >= 0.75 and stoch_k >= 75:
        signals.append(_signal("Mean Reversion Agent", "OPEN_SHORT", "SHORT", 0.60 + (rsi - 68) / 100, "RSI, Bollinger %B, and stochastic show overbought conditions.", "Overbought can persist in strong uptrends.", "RSI, Bollinger %B, Stochastic"))
    else:
        signals.append(_signal("Mean Reversion Agent", "HOLD", "FLAT", 0.50, "Reversion indicators are neutral.", "No reversion edge.", "RSI, Bollinger %B, Stochastic"))

    if close > high_20 and volume_z > 0 and macd_hist > 0:
        signals.append(_signal("Breakout Agent", "OPEN_LONG", "LONG", 0.70 + min(0.06, volume_z * 0.02), "Price broke the 20-bar high with volume and MACD confirmation.", "False breakouts are common after news spikes.", "20-bar high, volume z-score, MACD"))
    elif close < low_20 and volume_z > 0 and macd_hist < 0:
        signals.append(_signal("Breakout Agent", "OPEN_SHORT", "SHORT", 0.70 + min(0.06, volume_z * 0.02), "Price broke the 20-bar low with volume and MACD confirmation.", "Short breakdowns can reverse violently.", "20-bar low, volume z-score, MACD"))
    else:
        signals.append(_signal("Breakout Agent", "HOLD", "FLAT", 0.51, "No confirmed range breakout.", "Wait for price, volume, and MACD confirmation.", "20-bar range, volume z-score, MACD"))

    if ret_5 > 0.02 and ret_20 > 0 and adx >= 18:
        signals.append(_signal("Momentum Agent", "OPEN_LONG", "LONG", 0.62 + min(0.20, ret_5 * 4) + min(0.04, adx / 800), "Short/medium momentum is positive and ADX supports trend strength.", "Momentum can reverse after crowded moves.", "5-bar return, 20-bar return, ADX"))
    elif ret_5 < -0.02 and ret_20 < 0 and adx >= 18:
        signals.append(_signal("Momentum Agent", "OPEN_SHORT", "SHORT", 0.62 + min(0.20, abs(ret_5) * 4) + min(0.04, adx / 800), "Short/medium momentum is negative and ADX supports trend strength.", "Negative momentum can snap back after capitulation.", "5-bar return, 20-bar return, ADX"))
    else:
        signals.append(_signal("Momentum Agent", "HOLD", "FLAT", 0.50, "Momentum or ADX is not aligned enough.", "Signal below threshold.", "5-bar return, 20-bar return, ADX"))

    if news_score > 0.30:
        signals.append(_signal("News Sentiment Agent", "OPEN_LONG", "LONG", 0.58 + min(0.25, news_score / 2), "Aggregate news sentiment is materially positive.", "News sentiment can be stale or already priced in.", "provider news sentiment, keywords"))
    elif news_score < -0.30:
        signals.append(_signal("News Sentiment Agent", "OPEN_SHORT", "SHORT", 0.58 + min(0.25, abs(news_score) / 2), "Aggregate news sentiment is materially negative.", "Headline risk can reverse as details emerge.", "provider news sentiment, keywords"))
    else:
        signals.append(_signal("News Sentiment Agent", "HOLD", "FLAT", 0.52, "News sentiment is mixed or neutral.", "No strong news edge.", "provider news sentiment, keywords"))

    if abs(news_score) > 0.55 or vol > 0.55 or atr_pct > 0.08:
        signals.append(_signal("Event Risk Agent", "REDUCE_RISK", "FLAT", 0.72, "Event/news, volatility, or ATR risk is elevated.", "This agent is defensive and may miss profitable breakouts.", "news score, realized volatility, ATR"))
    elif ensemble_probability > 0.60 and vol < 0.40:
        signals.append(_signal("Event Risk Agent", "OPEN_LONG", "LONG", 0.58, "No major event-risk block and model is constructive.", "Event calendar is not fully connected yet.", "news score, model probability, volatility"))
    else:
        signals.append(_signal("Event Risk Agent", "HOLD", "FLAT", 0.54, "No decisive event-risk signal.", "Calendar coverage is still incomplete.", "news score, model probability, volatility"))

    if vol > 0.50 or atr_pct > 0.07:
        signals.append(_signal("Volatility Risk Agent", "REDUCE_RISK", "FLAT", 0.76, "Realized volatility or ATR is above risk threshold.", "Defensive agent prioritizes capital preservation.", "20-period annualized volatility, ATR"))
    elif vol < 0.30 and ensemble_probability > 0.56:
        signals.append(_signal("Volatility Risk Agent", "OPEN_LONG", "LONG", 0.58, "Volatility is controlled and model is mildly bullish.", "Low volatility can precede expansion.", "volatility, model probability"))
    elif vol < 0.30 and ensemble_probability < 0.44:
        signals.append(_signal("Volatility Risk Agent", "OPEN_SHORT", "SHORT", 0.58, "Volatility is controlled and model is mildly bearish.", "Low volatility can precede expansion.", "volatility, model probability"))
    else:
        signals.append(_signal("Volatility Risk Agent", "HOLD", "FLAT", 0.52, "Volatility does not support aggressive exposure.", "Wait for clearer risk/reward.", "volatility, model probability"))

    long_votes = sum(signal.target_position == "LONG" for signal in signals)
    short_votes = sum(signal.target_position == "SHORT" for signal in signals)
    risk_blocks = sum(signal.action == "REDUCE_RISK" for signal in signals)
    if risk_blocks >= 2:
        signals.append(_signal("Meta Ensemble Agent", "REDUCE_RISK", "FLAT", 0.74, "Multiple risk agents advise reducing exposure.", "Meta-agent can become too cautious during volatile trends.", "all agent votes"))
    elif long_votes >= short_votes + 2 and ensemble_probability >= 0.55:
        signals.append(_signal("Meta Ensemble Agent", "OPEN_LONG", "LONG", min(0.88, 0.55 + long_votes / 20 + ensemble_probability / 5), "Agent vote is net bullish and model probability supports it.", "Consensus does not guarantee future returns.", "agent votes, model probability"))
    elif short_votes >= long_votes + 2 and ensemble_probability <= 0.48:
        signals.append(_signal("Meta Ensemble Agent", "OPEN_SHORT", "SHORT", min(0.88, 0.55 + short_votes / 20 + (1 - ensemble_probability) / 5), "Agent vote is net bearish and model probability supports it.", "Short consensus still needs borrow/margin checks in live trading.", "agent votes, model probability"))
    else:
        signals.append(_signal("Meta Ensemble Agent", "HOLD", "FLAT", 0.53, "Agents are mixed; no high-conviction consensus.", "Avoid overtrading when agents disagree.", "agent votes, model probability"))

    return pd.DataFrame([signal.__dict__ for signal in signals])


def read_trades() -> pd.DataFrame:
    if not TRADE_FILE.exists():
        return _empty_trade_frame()
    trades = pd.read_csv(TRADE_FILE)
    for col in ["quantity", "entry_price", "current_price", "exit_price", "unrealized_pnl", "realized_pnl", "return_pct", "confidence"]:
        if col in trades.columns:
            trades[col] = pd.to_numeric(trades[col], errors="coerce")
    return trades


def save_trades(trades: pd.DataFrame) -> None:
    TRADE_FILE.parent.mkdir(parents=True, exist_ok=True)
    trades.to_csv(TRADE_FILE, index=False)


def mark_to_market(trades: pd.DataFrame, current_price: float) -> pd.DataFrame:
    if trades.empty:
        return trades
    out = trades.copy()
    open_mask = out["status"] == "OPEN"
    direction = out.loc[open_mask, "side"].map({"LONG": 1, "SHORT": -1}).fillna(1)
    price_move = (out.loc[open_mask, "current_price"].fillna(current_price) * 0) + current_price - out.loc[open_mask, "entry_price"]
    out.loc[open_mask, "current_price"] = current_price
    out.loc[open_mask, "unrealized_pnl"] = price_move * out.loc[open_mask, "quantity"] * direction
    out.loc[open_mask, "return_pct"] = (current_price / out.loc[open_mask, "entry_price"] - 1) * direction
    return out


def mark_symbol_to_market(trades: pd.DataFrame, symbol: str, current_price: float) -> pd.DataFrame:
    if trades.empty:
        return trades
    out = trades.copy()
    open_mask = (out["status"] == "OPEN") & (out["symbol"] == symbol)
    direction = out.loc[open_mask, "side"].map({"LONG": 1, "SHORT": -1}).fillna(1)
    out.loc[open_mask, "current_price"] = current_price
    out.loc[open_mask, "unrealized_pnl"] = (
        (current_price - out.loc[open_mask, "entry_price"]) * out.loc[open_mask, "quantity"] * direction
    )
    out.loc[open_mask, "return_pct"] = (
        (current_price / out.loc[open_mask, "entry_price"] - 1) * direction
    )
    return out


def _close_trade(trades: pd.DataFrame, idx: int, current_price: float, now: str, reason: str) -> None:
    trade = trades.loc[idx]
    direction = 1 if trade["side"] == "LONG" else -1
    realized = (current_price - float(trade["entry_price"])) * float(trade["quantity"]) * direction
    trades.loc[idx, "status"] = "CLOSED"
    trades.loc[idx, "exit_time"] = now
    trades.loc[idx, "exit_price"] = current_price
    trades.loc[idx, "realized_pnl"] = realized
    trades.loc[idx, "unrealized_pnl"] = 0.0
    trades.loc[idx, "return_pct"] = (current_price / float(trade["entry_price"]) - 1) * direction
    trades.loc[idx, "exit_reason"] = reason


def run_ai_paper_cycle(
    symbol: str,
    features: pd.DataFrame,
    signals: pd.DataFrame,
    quantity: int,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    current_price = float(_latest(features)["Close"])
    now = datetime.now().isoformat(timespec="seconds")
    quantity = max(1, int(quantity))
    trades = mark_symbol_to_market(read_trades(), symbol, current_price)
    events: list[dict[str, object]] = []

    for idx, trade in trades[trades["status"] == "OPEN"].iterrows():
        signal_row = signals[signals["strategy"] == trade["strategy"]]
        action = signal_row.iloc[0]["action"] if not signal_row.empty else "HOLD"
        target = signal_row.iloc[0]["target_position"] if not signal_row.empty else trade["side"]
        ret = float(trade.get("return_pct", 0))
        exit_reason = ""
        if ret >= take_profit_pct:
            exit_reason = f"Take profit triggered at {ret:.2%}."
        elif ret <= -abs(stop_loss_pct):
            exit_reason = f"Stop loss triggered at {ret:.2%}."
        elif action == "REDUCE_RISK":
            exit_reason = "Agent requested risk reduction."
        elif trade["side"] != target and target in {"LONG", "SHORT", "FLAT"}:
            exit_reason = f"Agent target changed from {trade['side']} to {target}."
        if exit_reason:
            _close_trade(trades, idx, current_price, now, exit_reason)
            events.append({"symbol": trade["symbol"], "strategy": trade["strategy"], "event": "closed", "reason": exit_reason})

    open_keys = {(row["strategy"], row["symbol"], row["side"]) for _, row in trades[trades["status"] == "OPEN"].iterrows()}
    new_rows = []
    for _, signal in signals.iterrows():
        if signal["target_position"] not in {"LONG", "SHORT"} or signal["action"] not in {"OPEN_LONG", "OPEN_SHORT"}:
            continue
        key = (signal["strategy"], symbol, signal["target_position"])
        if key in open_keys:
            continue
        new_rows.append(
            {
                "trade_id": str(uuid4()),
                "strategy": signal["strategy"],
                "symbol": symbol,
                "side": signal["target_position"],
                "quantity": quantity,
                "entry_time": now,
                "entry_price": current_price,
                "current_price": current_price,
                "exit_time": "",
                "exit_price": np.nan,
                "status": "OPEN",
                "unrealized_pnl": 0.0,
                "realized_pnl": 0.0,
                "return_pct": 0.0,
                "confidence": float(signal["confidence"]),
                "entry_reason": signal["reason"],
                "exit_reason": "",
            }
        )
        events.append({"symbol": symbol, "strategy": signal["strategy"], "event": f"opened {signal['target_position']}", "reason": signal["reason"]})

    if new_rows:
        new_frame = pd.DataFrame(new_rows)
        trades = new_frame if trades.empty else pd.concat([trades, new_frame], ignore_index=True)
    trades = mark_symbol_to_market(trades, symbol, current_price)
    save_trades(trades)
    return trades, pd.DataFrame(events)


def summarize_performance(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame([{"metric": "Total Trades", "value": "0"}, {"metric": "Total P&L", "value": "$0.00"}])
    total_realized = float(trades["realized_pnl"].fillna(0).sum())
    total_unrealized = float(trades["unrealized_pnl"].fillna(0).sum())
    closed = trades[trades["status"] == "CLOSED"]
    wins = int((closed["realized_pnl"].fillna(0) > 0).sum()) if not closed.empty else 0
    win_rate = wins / len(closed) if len(closed) else 0
    return pd.DataFrame(
        [
            {"metric": "Open Positions", "value": str(int((trades["status"] == "OPEN").sum()))},
            {"metric": "Closed Trades", "value": str(len(closed))},
            {"metric": "Win Rate", "value": f"{win_rate:.1%}"},
            {"metric": "Realized P&L", "value": f"${total_realized:.2f}"},
            {"metric": "Unrealized P&L", "value": f"${total_unrealized:.2f}"},
            {"metric": "Total P&L", "value": f"${total_realized + total_unrealized:.2f}"},
        ]
    )


def trust_score_table(trades: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for agent in AGENTS:
        agent_trades = trades[trades["strategy"] == agent] if not trades.empty else pd.DataFrame()
        closed = agent_trades[agent_trades["status"] == "CLOSED"] if not agent_trades.empty else pd.DataFrame()
        realized = float(closed["realized_pnl"].fillna(0).sum()) if not closed.empty else 0.0
        win_rate = float((closed["realized_pnl"].fillna(0) > 0).mean()) if not closed.empty else 0.0
        avg_return = float(closed["return_pct"].fillna(0).mean()) if not closed.empty else 0.0
        trade_count = len(closed)
        signal_row = signals[signals["strategy"] == agent]
        confidence = float(signal_row["confidence"].iloc[0]) if not signal_row.empty else 0.5
        trust = 50 + win_rate * 25 + np.tanh(realized / 100) * 15 + np.tanh(avg_return * 20) * 10
        if trade_count < 5:
            trust = trust * 0.75
        rows.append(
            {
                "agent": agent,
                "trust_score": round(max(0, min(100, trust)), 1),
                "closed_trades": trade_count,
                "win_rate": round(win_rate, 3),
                "realized_pnl": round(realized, 2),
                "avg_return": round(avg_return, 4),
                "current_confidence": round(confidence, 3),
                "status": "learning" if trade_count < 5 else "established",
            }
        )
    return pd.DataFrame(rows).sort_values("trust_score", ascending=False)


def replay_strategies(features: pd.DataFrame, news_score: float, ensemble_probability: float) -> pd.DataFrame:
    clean = features.dropna().tail(180).copy()
    rows = []
    for agent in AGENTS:
        side: str | None = None
        entry: float | None = None
        pnl = 0.0
        wins = 0
        closed = 0
        for end in range(60, len(clean)):
            window = clean.iloc[:end].copy()
            signal = generate_strategy_signals(window, news_score, ensemble_probability)
            target = signal.loc[signal["strategy"] == agent, "target_position"].iloc[0]
            price = float(window.tail(1)["Close"].iloc[0])
            if side is None and target in {"LONG", "SHORT"}:
                side = target
                entry = price
            elif side is not None and target != side:
                direction = 1 if side == "LONG" else -1
                trade_pnl = (price - float(entry)) * direction
                pnl += trade_pnl
                wins += int(trade_pnl > 0)
                closed += 1
                side = target if target in {"LONG", "SHORT"} else None
                entry = price if side else None
        if side is not None and entry is not None:
            direction = 1 if side == "LONG" else -1
            pnl += (float(clean.tail(1)["Close"].iloc[0]) - entry) * direction
        rows.append(
            {
                "agent": agent,
                "replay_bars": len(clean),
                "closed_trades": closed,
                "win_rate": round(wins / closed, 3) if closed else 0,
                "pnl_per_share": round(pnl, 3),
            }
        )
    return pd.DataFrame(rows)
