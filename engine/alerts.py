from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class AlertRuleConfig:
    price_above: float | None = None
    price_below: float | None = None
    min_model_probability: float = 0.65
    max_risk_volatility: float = 0.45
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    min_abs_news_score: float = 0.35


def evaluate_alerts(
    symbol: str,
    features: pd.DataFrame,
    news_score: float,
    ensemble_probability: float,
    config: AlertRuleConfig,
) -> pd.DataFrame:
    clean = features.dropna()
    if clean.empty:
        return pd.DataFrame(columns=["severity", "type", "symbol", "message", "value"])

    last = clean.tail(1).iloc[0]
    alerts: list[dict[str, object]] = []
    close = float(last["Close"])
    rsi = float(last["rsi_14"])
    vol = float(last["vol_20"])
    ma_gap = float(last["ma_gap_10_20"])

    def add(severity: str, alert_type: str, message: str, value: object) -> None:
        alerts.append(
            {
                "severity": severity,
                "type": alert_type,
                "symbol": symbol,
                "message": message,
                "value": value,
            }
        )

    if config.price_above is not None and close >= config.price_above:
        add("info", "price", f"{symbol} traded above the configured upper trigger.", f"{close:.2f}")
    if config.price_below is not None and close <= config.price_below:
        add("warning", "price", f"{symbol} traded below the configured lower trigger.", f"{close:.2f}")
    if ensemble_probability >= config.min_model_probability:
        add("info", "model", "Model ensemble is above the bullish probability threshold.", f"{ensemble_probability:.1%}")
    if ensemble_probability <= 1 - config.min_model_probability:
        add("warning", "model", "Model ensemble is below the bearish probability threshold.", f"{ensemble_probability:.1%}")
    if vol >= config.max_risk_volatility:
        add("critical", "risk", "Realized volatility is above the configured risk threshold.", f"{vol:.1%}")
    if rsi >= config.rsi_overbought:
        add("warning", "technical", "RSI is overbought.", f"{rsi:.1f}")
    if rsi <= config.rsi_oversold:
        add("info", "technical", "RSI is oversold.", f"{rsi:.1f}")
    if ma_gap > 0.01:
        add("info", "technical", "Short moving average is above medium moving average.", f"{ma_gap:.2%}")
    if ma_gap < -0.01:
        add("warning", "technical", "Short moving average is below medium moving average.", f"{ma_gap:.2%}")
    if abs(news_score) >= config.min_abs_news_score:
        side = "positive" if news_score > 0 else "negative"
        add("warning" if news_score < 0 else "info", "news", f"Aggregate news sentiment is materially {side}.", f"{news_score:.3f}")

    if not alerts:
        add("info", "system", "No alert thresholds are currently triggered.", "normal")
    return pd.DataFrame(alerts)
