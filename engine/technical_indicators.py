from __future__ import annotations

import math

import numpy as np
import pandas as pd


def add_technical_indicators(df: pd.DataFrame, news_score: float = 0.0) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    volume = out["Volume"]

    out["ret_1d"] = close.pct_change()
    out["ret_5d"] = close.pct_change(5)
    out["vol_20"] = out["ret_1d"].rolling(20).std() * math.sqrt(252)
    out["ma_10"] = close.rolling(10).mean()
    out["ma_20"] = close.rolling(20).mean()
    out["ma_50"] = close.rolling(50).mean()
    out["ma_gap_10_20"] = (out["ma_10"] / out["ma_20"]) - 1
    out["ema_12"] = close.ewm(span=12, adjust=False).mean()
    out["ema_26"] = close.ewm(span=26, adjust=False).mean()
    out["ema_50"] = close.ewm(span=50, adjust=False).mean()

    out["macd"] = out["ema_12"] - out["ema_26"]
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    out["macd_cross"] = np.sign(out["macd"] - out["macd_signal"]).diff().fillna(0)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi_14"] = 100 - (100 / (1 + rs))

    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_mid + 2 * bb_std
    out["bb_lower"] = bb_mid - 2 * bb_std
    out["bb_width"] = (out["bb_upper"] - out["bb_lower"]) / bb_mid
    out["bb_percent_b"] = (close - out["bb_lower"]) / (out["bb_upper"] - out["bb_lower"])

    true_range = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = true_range.rolling(14).mean()
    out["atr_pct"] = out["atr_14"] / close

    low_14 = low.rolling(14).min()
    high_14 = high.rolling(14).max()
    out["stoch_k"] = 100 * (close - low_14) / (high_14 - low_14)
    out["stoch_d"] = out["stoch_k"].rolling(3).mean()

    typical_price = (high + low + close) / 3
    cumulative_volume = volume.cumsum().replace(0, np.nan)
    out["vwap"] = (typical_price * volume).cumsum() / cumulative_volume
    out["vwap_gap"] = (close / out["vwap"]) - 1

    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    atr = true_range.rolling(14).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.rolling(14).mean() / atr
    minus_di = 100 * minus_dm.rolling(14).mean() / atr
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)) * 100
    out["adx_14"] = dx.rolling(14).mean()

    out["volume_z"] = (volume - volume.rolling(20).mean()) / volume.rolling(20).std()
    out["news_score"] = news_score
    out["target_up_5d"] = (close.shift(-5) > close).astype(int)
    return out.replace([np.inf, -np.inf], np.nan)


def latest_indicator_snapshot(features: pd.DataFrame) -> pd.DataFrame:
    if features.empty:
        return pd.DataFrame({"message": ["No technical indicator snapshot available yet."]})
    row = features.tail(1).iloc[0]
    items = [
        ("MACD", row.get("macd"), "Bullish" if row.get("macd", 0) > row.get("macd_signal", 0) else "Bearish"),
        ("MACD Signal", row.get("macd_signal"), "Signal line reference"),
        ("MACD Histogram", row.get("macd_hist"), "Momentum expanding" if row.get("macd_hist", 0) > 0 else "Momentum weakening"),
        ("RSI 14", row.get("rsi_14"), _rsi_state(float(row.get("rsi_14", 50)))),
        ("EMA 12", row.get("ema_12"), "Fast trend"),
        ("EMA 26", row.get("ema_26"), "Slow trend"),
        ("Bollinger %B", row.get("bb_percent_b"), _bb_state(float(row.get("bb_percent_b", 0.5)))),
        ("Bollinger Width", row.get("bb_width"), "Volatility band width"),
        ("ATR %", row.get("atr_pct"), "Range risk"),
        ("VWAP Gap", row.get("vwap_gap"), "Above VWAP" if row.get("vwap_gap", 0) > 0 else "Below VWAP"),
        ("Stochastic K", row.get("stoch_k"), _stoch_state(float(row.get("stoch_k", 50)))),
        ("ADX 14", row.get("adx_14"), "Trending" if row.get("adx_14", 0) >= 25 else "Weak trend"),
        ("Volume Z", row.get("volume_z"), "Volume spike" if row.get("volume_z", 0) >= 1.5 else "Normal volume"),
    ]
    rows = []
    for name, value, interpretation in items:
        rows.append(
            {
                "indicator": name,
                "value": _format_value(value),
                "interpretation": interpretation,
            }
        )
    return pd.DataFrame(rows)


def technical_score_snapshot(features: pd.DataFrame) -> pd.DataFrame:
    if features.empty:
        return pd.DataFrame({"message": ["No technical score available yet."]})
    row = features.tail(1).iloc[0]
    scores = []
    scores.append(_score_row("Trend", row.get("ma_10", 0) > row.get("ma_20", 0) > row.get("ma_50", 0), row.get("ma_10", 0) < row.get("ma_20", 0) < row.get("ma_50", 0)))
    scores.append(_score_row("MACD", row.get("macd", 0) > row.get("macd_signal", 0), row.get("macd", 0) < row.get("macd_signal", 0)))
    scores.append(_score_row("RSI", 35 <= row.get("rsi_14", 50) <= 68, row.get("rsi_14", 50) > 74 or row.get("rsi_14", 50) < 26))
    scores.append(_score_row("Bollinger", row.get("bb_percent_b", 0.5) > 0.55, row.get("bb_percent_b", 0.5) < 0.20 or row.get("bb_percent_b", 0.5) > 0.95))
    scores.append(_score_row("VWAP", row.get("vwap_gap", 0) > 0, row.get("vwap_gap", 0) < -0.015))
    scores.append(_score_row("ADX", row.get("adx_14", 0) >= 25 and row.get("ret_5d", 0) > 0, row.get("adx_14", 0) >= 25 and row.get("ret_5d", 0) < 0))
    frame = pd.DataFrame(scores)
    frame["score"] = frame["score"].round(2)
    return frame


def _score_row(component: str, bullish: bool, bearish: bool) -> dict[str, object]:
    if bullish and not bearish:
        return {"component": component, "bias": "Bullish", "score": 1.0}
    if bearish and not bullish:
        return {"component": component, "bias": "Bearish / Risk", "score": -1.0}
    return {"component": component, "bias": "Neutral", "score": 0.0}


def _rsi_state(value: float) -> str:
    if value >= 70:
        return "Overbought"
    if value <= 30:
        return "Oversold"
    return "Neutral"


def _bb_state(value: float) -> str:
    if value >= 1:
        return "Above upper band"
    if value <= 0:
        return "Below lower band"
    if value >= 0.8:
        return "Near upper band"
    if value <= 0.2:
        return "Near lower band"
    return "Inside band"


def _stoch_state(value: float) -> str:
    if value >= 80:
        return "Overbought"
    if value <= 20:
        return "Oversold"
    return "Neutral"


def _format_value(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if math.isnan(number):
        return "n/a"
    return f"{number:.4f}"
