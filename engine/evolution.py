from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd


REGISTRY_FILE = Path("data/evolution_model_registry.csv")
PREDICTION_FILE = Path("data/evolution_predictions.csv")


MODEL_SPECS = [
    {
        "model_id": "news_pulse",
        "model_name": "News Pulse Model",
        "family": "news_nlp",
        "description": "Uses latest news sentiment and event keywords to predict direction.",
    },
    {
        "model_id": "kline_trend",
        "model_name": "K-Line Trend Model",
        "family": "technical_trend",
        "description": "Uses moving-average structure and trend slope from K-line data.",
    },
    {
        "model_id": "momentum_breakout",
        "model_name": "Momentum Breakout Model",
        "family": "momentum",
        "description": "Uses recent returns, range breaks, and volume confirmation.",
    },
    {
        "model_id": "risk_reversion",
        "model_name": "Risk Reversion Model",
        "family": "risk_reversion",
        "description": "Uses RSI and volatility to detect reversal or avoidance setups.",
    },
    {
        "model_id": "hybrid_meta",
        "model_name": "Hybrid Meta Model",
        "family": "meta",
        "description": "Combines technical, news, and ensemble model probability.",
    },
]


@dataclass
class EvolutionConfig:
    horizon_bars: int = 5
    min_move: float = 0.002
    retire_score: float = 35.0
    active_score: float = 45.0
    bootstrap_bars: int = 220
    min_resolved_to_retire: int = 20


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _default_registry() -> pd.DataFrame:
    rows = []
    equal_weight = 1 / len(MODEL_SPECS)
    for spec in MODEL_SPECS:
        rows.append(
            {
                **spec,
                "weight": equal_weight,
                "score": 50.0,
                "status": "active",
                "total_predictions": 0,
                "resolved_predictions": 0,
                "accuracy": 0.0,
                "avg_realized_return": 0.0,
                "last_updated": "",
            }
        )
    return pd.DataFrame(rows)


def read_registry() -> pd.DataFrame:
    if not REGISTRY_FILE.exists():
        registry = _default_registry()
        save_registry(registry)
        return registry
    registry = pd.read_csv(REGISTRY_FILE)
    known_ids = set(registry["model_id"]) if "model_id" in registry.columns else set()
    missing = [spec for spec in MODEL_SPECS if spec["model_id"] not in known_ids]
    if missing:
        registry = pd.concat([registry, pd.DataFrame([{**spec, "weight": 0.0, "score": 50.0, "status": "active", "total_predictions": 0, "resolved_predictions": 0, "accuracy": 0.0, "avg_realized_return": 0.0, "last_updated": ""} for spec in missing])], ignore_index=True)
        registry = _normalize_weights(registry)
        save_registry(registry)
    return registry


def save_registry(registry: pd.DataFrame) -> None:
    REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    registry.to_csv(REGISTRY_FILE, index=False)


def read_predictions() -> pd.DataFrame:
    if not PREDICTION_FILE.exists():
        return pd.DataFrame(
            columns=[
                "prediction_id",
                "created_at",
                "symbol",
                "model_id",
                "model_name",
                "prediction",
                "action",
                "confidence",
                "entry_bar_time",
                "entry_price",
                "horizon_bars",
                "target_bar_time",
                "resolved_at",
                "exit_price",
                "realized_return",
                "correct",
                "status",
                "rationale",
                "news_score",
                "ensemble_probability",
            ]
        )
    return pd.read_csv(PREDICTION_FILE)


def save_predictions(predictions: pd.DataFrame) -> None:
    PREDICTION_FILE.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(PREDICTION_FILE, index=False)


def _normalize_weights(registry: pd.DataFrame) -> pd.DataFrame:
    out = registry.copy()
    active = out["status"].isin(["active", "watch"])
    raw = out.loc[active, "score"].clip(lower=1)
    total = float(raw.sum())
    out["weight"] = 0.0
    if total > 0:
        out.loc[active, "weight"] = raw / total
    return out


def _classify_return(ret: float, min_move: float) -> str:
    if ret > min_move:
        return "UP"
    if ret < -min_move:
        return "DOWN"
    return "FLAT"


def _action_from_prediction(prediction: str) -> str:
    return {"UP": "SIM_LONG", "DOWN": "SIM_SHORT", "FLAT": "HOLD"}.get(prediction, "HOLD")


def _predict_from_row(
    model_id: str,
    row: pd.Series,
    history: pd.DataFrame,
    news_score: float,
    ensemble_probability: float,
    min_move: float,
) -> tuple[str, float, str]:
    close = float(row["Close"])
    ma10 = float(row.get("ma_10", np.nan))
    ma20 = float(row.get("ma_20", np.nan))
    ma50 = float(row.get("ma_50", np.nan))
    rsi = float(row.get("rsi_14", 50))
    vol = float(row.get("vol_20", 0.3))
    ret_5 = float(row.get("ret_5d", 0))
    volume_z = float(row.get("volume_z", 0))
    macd_hist = float(row.get("macd_hist", 0))
    bb_percent_b = float(row.get("bb_percent_b", 0.5))
    atr_pct = float(row.get("atr_pct", 0.03))
    vwap_gap = float(row.get("vwap_gap", 0))
    adx = float(row.get("adx_14", 0))
    high_20 = float(history["High"].tail(20).max()) if len(history) >= 20 else close
    low_20 = float(history["Low"].tail(20).min()) if len(history) >= 20 else close

    if model_id == "news_pulse":
        if news_score > 0.25:
            return "UP", min(0.9, 0.55 + abs(news_score) * 0.35), "Latest news sentiment is positive."
        if news_score < -0.25:
            return "DOWN", min(0.9, 0.55 + abs(news_score) * 0.35), "Latest news sentiment is negative."
        return "FLAT", 0.52, "Latest news sentiment is mixed or neutral."

    if model_id == "kline_trend":
        if ma10 > ma20 > ma50 and macd_hist > 0 and vwap_gap > 0:
            return "UP", min(0.9, 0.60 + abs(ma10 / ma20 - 1) * 8 + min(0.08, adx / 500)), "K-line, MACD, and VWAP confirm a bullish trend."
        if ma10 < ma20 < ma50 and macd_hist < 0 and vwap_gap < 0:
            return "DOWN", min(0.9, 0.60 + abs(ma10 / ma20 - 1) * 8 + min(0.08, adx / 500)), "K-line, MACD, and VWAP confirm a bearish trend."
        return "FLAT", 0.51, "K-line trend is not aligned."

    if model_id == "momentum_breakout":
        if ret_5 > min_move * 6 or (close >= high_20 and volume_z > 0 and macd_hist > 0):
            return "UP", min(0.88, 0.58 + max(ret_5, 0) * 5 + max(volume_z, 0) * 0.03 + min(0.05, max(bb_percent_b - 0.5, 0) / 8)), "Momentum, breakout, volume, and MACD support upside."
        if ret_5 < -min_move * 6 or (close <= low_20 and volume_z > 0 and macd_hist < 0):
            return "DOWN", min(0.88, 0.58 + abs(min(ret_5, 0)) * 5 + max(volume_z, 0) * 0.03 + min(0.05, max(0.5 - bb_percent_b, 0) / 8)), "Momentum, breakdown, volume, and MACD support downside."
        return "FLAT", 0.50, "Momentum is below threshold."

    if model_id == "risk_reversion":
        if vol > 0.55 or atr_pct > 0.08:
            return "FLAT", 0.74, "Volatility or ATR is too high; avoid directional exposure."
        if rsi < 32 and bb_percent_b <= 0.20:
            return "UP", min(0.84, 0.60 + (32 - rsi) / 100), "RSI and Bollinger %B show oversold reversal conditions."
        if rsi > 68 and bb_percent_b >= 0.80:
            return "DOWN", min(0.84, 0.60 + (rsi - 68) / 100), "RSI and Bollinger %B show overbought pullback conditions."
        return "FLAT", 0.52, "Risk/reversion model sees no edge."

    if model_id == "hybrid_meta":
        technical_score = 0.0
        if ma10 > ma20:
            technical_score += 0.25
        elif ma10 < ma20:
            technical_score -= 0.25
        technical_score += 0.15 if macd_hist > 0 else -0.15 if macd_hist < 0 else 0.0
        technical_score += 0.10 if vwap_gap > 0 else -0.10 if vwap_gap < 0 else 0.0
        technical_score += 0.08 if adx >= 25 and ret_5 > 0 else -0.08 if adx >= 25 and ret_5 < 0 else 0.0
        technical_score += max(-0.25, min(0.25, ret_5 * 5))
        model_score = (ensemble_probability - 0.5) * 1.2
        score = technical_score + news_score * 0.35 + model_score
        if score > 0.18:
            return "UP", min(0.9, 0.55 + abs(score) * 0.45), "Hybrid model combines bullish technical, news, and ensemble inputs."
        if score < -0.18:
            return "DOWN", min(0.9, 0.55 + abs(score) * 0.45), "Hybrid model combines bearish technical, news, and ensemble inputs."
        return "FLAT", 0.54, "Hybrid model does not have enough agreement."

    return "FLAT", 0.50, "Unknown model."


def generate_current_predictions(
    symbol: str,
    features: pd.DataFrame,
    news_score: float,
    ensemble_probability: float,
    config: EvolutionConfig | None = None,
) -> pd.DataFrame:
    cfg = config or EvolutionConfig()
    registry = read_registry()
    clean = features.dropna().copy()
    if clean.empty:
        return pd.DataFrame()
    row = clean.tail(1).iloc[0]
    rows = []
    for spec in MODEL_SPECS:
        registry_row = registry[registry["model_id"] == spec["model_id"]]
        status = registry_row["status"].iloc[0] if not registry_row.empty else "active"
        if status == "retired":
            continue
        prediction, confidence, rationale = _predict_from_row(
            spec["model_id"], row, clean, news_score, ensemble_probability, cfg.min_move
        )
        rows.append(
            {
                "prediction_id": str(uuid4()),
                "created_at": _now(),
                "symbol": symbol,
                "model_id": spec["model_id"],
                "model_name": spec["model_name"],
                "prediction": prediction,
                "action": _action_from_prediction(prediction),
                "confidence": round(confidence, 3),
                "entry_bar_time": str(row["Date"]),
                "entry_price": float(row["Close"]),
                "horizon_bars": cfg.horizon_bars,
                "target_bar_time": "",
                "resolved_at": "",
                "exit_price": np.nan,
                "realized_return": np.nan,
                "correct": np.nan,
                "status": "pending",
                "rationale": rationale,
                "news_score": round(float(news_score), 4),
                "ensemble_probability": round(float(ensemble_probability), 4),
            }
        )
    return pd.DataFrame(rows)


def append_current_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty:
        return read_predictions()
    existing = read_predictions()
    if not existing.empty:
        recent = existing[existing["status"] == "pending"]
        keys = set(zip(recent["symbol"], recent["model_id"], recent["entry_bar_time"]))
        predictions = predictions[
            ~predictions.apply(lambda row: (row["symbol"], row["model_id"], row["entry_bar_time"]) in keys, axis=1)
        ]
    if predictions.empty:
        return existing
    combined = pd.concat([existing, predictions], ignore_index=True) if not existing.empty else predictions
    save_predictions(combined)
    return combined


def resolve_pending_predictions(
    symbol: str,
    features: pd.DataFrame,
    config: EvolutionConfig | None = None,
) -> pd.DataFrame:
    cfg = config or EvolutionConfig()
    predictions = read_predictions()
    if predictions.empty:
        return predictions
    clean = features.dropna().reset_index(drop=True)
    if clean.empty:
        return predictions
    symbol_mask = (predictions["symbol"] == symbol) & (predictions["status"] == "pending")
    for idx, pred in predictions[symbol_mask].iterrows():
        entry_time = str(pred["entry_bar_time"])
        matches = clean.index[clean["Date"].astype(str) == entry_time].tolist()
        if not matches:
            continue
        entry_idx = matches[0]
        target_idx = entry_idx + int(pred["horizon_bars"])
        if target_idx >= len(clean):
            continue
        exit_price = float(clean.loc[target_idx, "Close"])
        entry_price = float(pred["entry_price"])
        realized_return = exit_price / entry_price - 1
        actual = _classify_return(realized_return, cfg.min_move)
        correct = int(actual == pred["prediction"])
        if pred["prediction"] == "FLAT":
            realized_for_model = abs(realized_return) * -1 if actual != "FLAT" else cfg.min_move
        elif pred["prediction"] == "UP":
            realized_for_model = realized_return
        else:
            realized_for_model = -realized_return
        predictions.loc[idx, "status"] = "resolved"
        predictions.loc[idx, "resolved_at"] = _now()
        predictions.loc[idx, "target_bar_time"] = str(clean.loc[target_idx, "Date"])
        predictions.loc[idx, "exit_price"] = exit_price
        predictions.loc[idx, "realized_return"] = realized_for_model
        predictions.loc[idx, "correct"] = correct
    save_predictions(predictions)
    return predictions


def bootstrap_model_metrics(
    features: pd.DataFrame,
    news_score: float,
    ensemble_probability: float,
    config: EvolutionConfig | None = None,
) -> pd.DataFrame:
    cfg = config or EvolutionConfig()
    clean = features.dropna().tail(cfg.bootstrap_bars).reset_index(drop=True)
    rows = []
    if len(clean) <= cfg.horizon_bars + 60:
        return pd.DataFrame()
    has_historical_news = "news_score" in clean.columns and pd.to_numeric(
        clean["news_score"], errors="coerce"
    ).dropna().nunique() > 1
    for spec in MODEL_SPECS:
        # A current headline score copied across old K-lines is not historical
        # news and must not be used to backtest the news model. News Pulse learns
        # only from timestamped live predictions until a historical news store
        # is available.
        if spec["model_id"] == "news_pulse" and not has_historical_news:
            continue
        outcomes = []
        returns = []
        for idx in range(60, len(clean) - cfg.horizon_bars):
            history = clean.iloc[: idx + 1]
            row = clean.iloc[idx]
            row_news_score = float(row.get("news_score", 0.0)) if has_historical_news else 0.0
            prediction, confidence, _ = _predict_from_row(
                spec["model_id"], row, history, row_news_score, ensemble_probability, cfg.min_move
            )
            future_ret = float(clean.loc[idx + cfg.horizon_bars, "Close"] / row["Close"] - 1)
            actual = _classify_return(future_ret, cfg.min_move)
            outcomes.append(int(prediction == actual))
            if prediction == "UP":
                returns.append(future_ret)
            elif prediction == "DOWN":
                returns.append(-future_ret)
            else:
                returns.append(cfg.min_move if actual == "FLAT" else -abs(future_ret))
        accuracy = float(np.mean(outcomes)) if outcomes else 0.0
        avg_return = float(np.mean(returns)) if returns else 0.0
        score = 30 + accuracy * 45 + np.tanh(avg_return * 100) * 25
        rows.append(
            {
                "model_id": spec["model_id"],
                "bootstrap_predictions": len(outcomes),
                "bootstrap_accuracy": round(accuracy, 4),
                "bootstrap_avg_return": round(avg_return, 5),
                "bootstrap_score": round(max(0, min(100, score)), 2),
            }
        )
    return pd.DataFrame(rows)


def update_registry_from_results(
    bootstrap: pd.DataFrame,
    predictions: pd.DataFrame,
    config: EvolutionConfig | None = None,
) -> pd.DataFrame:
    cfg = config or EvolutionConfig()
    registry = read_registry()
    rows = []
    resolved = predictions[predictions["status"] == "resolved"] if not predictions.empty else pd.DataFrame()
    for _, reg in registry.iterrows():
        model_id = reg["model_id"]
        boot = bootstrap[bootstrap["model_id"] == model_id] if not bootstrap.empty else pd.DataFrame()
        model_resolved = resolved[resolved["model_id"] == model_id] if not resolved.empty else pd.DataFrame()
        boot_score = float(boot["bootstrap_score"].iloc[0]) if not boot.empty else float(reg["score"])
        live_accuracy = float(model_resolved["correct"].mean()) if not model_resolved.empty else np.nan
        live_return = float(model_resolved["realized_return"].mean()) if not model_resolved.empty else np.nan
        live_score = 30 + live_accuracy * 45 + np.tanh(live_return * 100) * 25 if not np.isnan(live_accuracy) else boot_score
        resolved_count = len(model_resolved)
        blended_score = boot_score * 0.55 + live_score * 0.45 if resolved_count else boot_score
        if blended_score < cfg.retire_score and resolved_count >= cfg.min_resolved_to_retire:
            status = "retired"
        elif blended_score < cfg.active_score:
            status = "watch"
        else:
            status = "active"
        rows.append(
            {
                **{key: reg[key] for key in ["model_id", "model_name", "family", "description"]},
                "weight": 0.0,
                "score": round(max(0, min(100, blended_score)), 2),
                "status": status,
                "total_predictions": int(len(predictions[predictions["model_id"] == model_id])) if not predictions.empty else int(reg.get("total_predictions", 0)),
                "resolved_predictions": int(resolved_count),
                "accuracy": round(live_accuracy if not np.isnan(live_accuracy) else float(boot["bootstrap_accuracy"].iloc[0]) if not boot.empty else 0.0, 4),
                "avg_realized_return": round(live_return if not np.isnan(live_return) else float(boot["bootstrap_avg_return"].iloc[0]) if not boot.empty else 0.0, 5),
                "last_updated": _now(),
            }
        )
    updated = _normalize_weights(pd.DataFrame(rows))
    save_registry(updated)
    return updated


def evolved_ensemble_decision(predictions: pd.DataFrame, registry: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame([{"item": "Decision", "value": "No predictions"}])
    latest_time = predictions["entry_bar_time"].max()
    latest = predictions[predictions["entry_bar_time"] == latest_time].copy()
    latest = latest.merge(
        registry[["model_id", "weight", "status"]].rename(columns={"status": "model_status"}),
        on="model_id",
        how="left",
    )
    latest = latest[latest["model_status"].isin(["active", "watch"])]
    if latest.empty:
        return pd.DataFrame([{"item": "Decision", "value": "No active models"}])
    direction_map = {"UP": 1, "DOWN": -1, "FLAT": 0}
    latest["direction"] = latest["prediction"].map(direction_map).fillna(0)
    latest["vote"] = latest["direction"] * latest["confidence"] * latest["weight"]
    score = float(latest["vote"].sum())
    confidence = float(abs(score) / max(0.001, latest["weight"].sum()))
    if score > 0.08:
        decision = "BULLISH / SIM_LONG"
    elif score < -0.08:
        decision = "BEARISH / SIM_SHORT"
    else:
        decision = "NEUTRAL / HOLD"
    return pd.DataFrame(
        [
            {"item": "Decision", "value": decision},
            {"item": "Evolved score", "value": f"{score:.4f}"},
            {"item": "Confidence", "value": f"{confidence:.1%}"},
            {"item": "Active model weight", "value": f"{latest['weight'].sum():.1%}"},
            {"item": "Prediction bar", "value": str(latest_time)},
        ]
    )


def run_evolution_cycle(
    symbol: str,
    features: pd.DataFrame,
    news_score: float,
    ensemble_probability: float,
    config: EvolutionConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = config or EvolutionConfig()
    resolved_predictions = resolve_pending_predictions(symbol, features, cfg)
    bootstrap = bootstrap_model_metrics(features, news_score, ensemble_probability, cfg)
    registry = update_registry_from_results(bootstrap, resolved_predictions, cfg)
    current = generate_current_predictions(symbol, features, news_score, ensemble_probability, cfg)
    predictions = append_current_predictions(current)
    registry = update_registry_from_results(bootstrap, predictions, cfg)
    decision = evolved_ensemble_decision(predictions[predictions["symbol"] == symbol], registry)
    return registry, predictions, current, decision
