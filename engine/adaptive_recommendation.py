from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np
import pandas as pd


PORTFOLIO_NAMES = [
    "AI Growth Portfolio",
    "AI Defensive Portfolio",
    "AI Long/Short Portfolio",
    "AI News-Driven Portfolio",
    "AI Momentum Portfolio",
    "AI Risk-Control Portfolio",
]


@dataclass(frozen=True)
class ClientRiskProfile:
    name: str
    target_gross_exposure: float
    max_leverage: float
    max_position_weight: float
    max_positions: int
    minimum_confidence: float
    stop_atr_multiple: float
    take_profit_multiple: float
    minimum_stop_pct: float
    maximum_stop_pct: float


RISK_PROFILES = {
    "LOW": ClientRiskProfile("LOW", 0.70, 1.0, 0.10, 6, 0.63, 1.25, 1.50, 0.015, 0.040),
    "MEDIUM": ClientRiskProfile("MEDIUM", 1.00, 1.25, 0.15, 10, 0.57, 1.75, 2.00, 0.020, 0.070),
    "HIGH": ClientRiskProfile("HIGH", 1.50, 2.0, 0.22, 14, 0.52, 2.50, 2.50, 0.030, 0.120),
}


def _finite_number(value: object, default: float) -> float:
    """Return a finite float, treating persisted NaN/inf values as missing."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def parse_holdings(text: str | None) -> dict[str, int]:
    """Parse `AAPL:10, TSLA:-3` or one holding per line.

    Positive quantities are long, negative quantities are short, and a blank
    value represents a new customer with no positions.
    """

    if not text or not str(text).strip():
        return {}
    holdings: dict[str, int] = {}
    parts = re.split(r"[,;\n]+", str(text))
    for raw in parts:
        item = raw.strip()
        if not item:
            continue
        match = re.fullmatch(r"([A-Za-z][A-Za-z0-9.\-]{0,14})\s*(?::|=|\s)\s*([+-]?\d+)", item)
        if not match:
            raise ValueError(f"Invalid holding '{item}'. Use SYMBOL:QUANTITY, for example AAPL:10 or TSLA:-3.")
        symbol = match.group(1).upper()
        quantity = int(match.group(2))
        if quantity:
            holdings[symbol] = holdings.get(symbol, 0) + quantity
    return {symbol: quantity for symbol, quantity in holdings.items() if quantity}


def learn_portfolio_weights(trades: pd.DataFrame) -> pd.DataFrame:
    """Learn conservative online weights from completed paper portfolio trades.

    A beta prior prevents one lucky trade from dominating. Only CLOSED trades
    are used, so open mark-to-market P&L cannot leak into future recommendations.
    """

    rows = []
    for name in PORTFOLIO_NAMES:
        if trades.empty or "portfolio" not in trades.columns or "status" not in trades.columns:
            closed = pd.DataFrame()
        else:
            closed = trades[
                trades["portfolio"].fillna("").astype(str).eq(name)
                & trades["status"].fillna("").astype(str).str.upper().eq("CLOSED")
            ].copy()
        returns = pd.to_numeric(closed.get("return_pct", pd.Series(dtype=float)), errors="coerce").dropna()
        wins = int((returns > 0).sum())
        count = int(len(returns))
        posterior_win_rate = (wins + 2.0) / (count + 4.0)
        average_return = float(returns.mean()) if count else 0.0
        downside = float(abs(min(0.0, returns.quantile(0.20)))) if count else 0.0
        evidence = 1.0 - math.exp(-count / 8.0)
        quality = (
            (posterior_win_rate - 0.50) * 1.8
            + math.tanh(average_return * 12.0) * 0.45
            - math.tanh(downside * 12.0) * 0.35
        )
        raw_weight = float(np.clip(1.0 + evidence * quality, 0.35, 1.80))
        rows.append(
            {
                "portfolio": name,
                "closed_trades": count,
                "posterior_win_rate": round(posterior_win_rate, 4),
                "average_return": round(average_return, 5),
                "downside_return": round(downside, 5),
                "evidence": round(evidence, 4),
                "raw_weight": raw_weight,
            }
        )
    result = pd.DataFrame(rows)
    mean_weight = float(result["raw_weight"].mean()) if not result.empty else 1.0
    result["adaptive_weight"] = (result["raw_weight"] / max(mean_weight, 0.01)).clip(0.35, 1.80).round(4)
    result["learning_state"] = result["closed_trades"].map(
        lambda count: "established" if count >= 20 else "learning" if count >= 5 else "prior-dominated"
    )
    return result.drop(columns=["raw_weight"])


def _regime_labels(news_score: float, ensemble_probability: float, volatility: float, atr_pct: float) -> tuple[str, str, str]:
    news_regime = "POSITIVE" if news_score >= 0.20 else "NEGATIVE" if news_score <= -0.20 else "NEUTRAL"
    trend_regime = "BULLISH" if ensemble_probability >= 0.58 else "BEARISH" if ensemble_probability <= 0.42 else "MIXED"
    risk_level = max(abs(float(volatility or 0.0)), abs(float(atr_pct or 0.0)))
    volatility_regime = "HIGH" if risk_level >= 0.055 else "LOW" if risk_level <= 0.020 else "NORMAL"
    return news_regime, trend_regime, volatility_regime


def _contextual_portfolio_weight(
    trades: pd.DataFrame,
    portfolio: str,
    base_weight: float,
    regimes: tuple[str, str, str],
) -> tuple[float, int]:
    """Adjust a strategy weight from closed trades in comparable market regimes."""

    required = {"portfolio", "status", "return_pct", "news_regime", "trend_regime", "volatility_regime"}
    if trades.empty or not required.issubset(trades.columns):
        return base_weight, 0
    closed = trades[
        trades["portfolio"].fillna("").astype(str).eq(portfolio)
        & trades["status"].fillna("").astype(str).str.upper().eq("CLOSED")
    ].copy()
    if closed.empty:
        return base_weight, 0
    news_regime, trend_regime, volatility_regime = regimes
    similarity = (
        closed["news_regime"].fillna("").astype(str).str.upper().eq(news_regime).astype(int)
        + closed["trend_regime"].fillna("").astype(str).str.upper().eq(trend_regime).astype(int)
        + closed["volatility_regime"].fillna("").astype(str).str.upper().eq(volatility_regime).astype(int)
    )
    comparable = closed[similarity >= 2].copy()
    returns = pd.to_numeric(comparable.get("return_pct", pd.Series(dtype=float)), errors="coerce").dropna()
    count = int(len(returns))
    if count < 3:
        return base_weight, count
    wins = int((returns > 0).sum())
    posterior_win_rate = (wins + 2.0) / (count + 4.0)
    average_return = float(returns.mean())
    evidence = 1.0 - math.exp(-count / 10.0)
    contextual_quality = (posterior_win_rate - 0.50) * 1.20 + math.tanh(average_return * 12.0) * 0.40
    modifier = float(np.clip(1.0 + evidence * contextual_quality, 0.65, 1.45))
    return float(np.clip(base_weight * modifier, 0.30, 2.20)), count


def merge_llm_news_signals(opportunities: pd.DataFrame, llm_signals: pd.DataFrame) -> pd.DataFrame:
    """Blend deep-news LLM features into already-computed market opportunities."""

    if opportunities.empty:
        return opportunities.copy()
    out = opportunities.copy()
    if "news_score" not in out.columns:
        out["news_score"] = 0.0
    out["lexical_news_score"] = pd.to_numeric(out["news_score"], errors="coerce").fillna(0.0).clip(-1, 1)
    defaults = {
        "llm_news_direction": 0.0,
        "llm_news_relevance": 0.0,
        "llm_news_novelty": 0.0,
        "llm_event_risk": 0.0,
        "llm_news_confidence": 0.0,
        "llm_news_horizon": "unknown",
        "llm_news_summary": "",
    }
    if llm_signals.empty or "symbol" not in llm_signals.columns:
        for column, value in defaults.items():
            out[column] = value
        out["composite_news_score"] = out["lexical_news_score"]
        out["news_analysis_mode"] = "lexical NLP fallback"
        return out

    signals = llm_signals.copy()
    signals["symbol"] = signals["symbol"].astype(str).str.upper()
    signals = signals.drop_duplicates("symbol", keep="last")
    out["symbol"] = out["symbol"].astype(str).str.upper()
    out = out.merge(signals, on="symbol", how="left")
    for column, value in defaults.items():
        if column not in out.columns:
            out[column] = value
        out[column] = out[column].fillna(value)
    for column in ["llm_news_direction", "llm_news_relevance", "llm_news_novelty", "llm_event_risk", "llm_news_confidence"]:
        out[column] = pd.to_numeric(out[column], errors="coerce").fillna(0.0).clip(-1 if column == "llm_news_direction" else 0, 1)
    def numeric_column(column: str, default: float = 0.0) -> pd.Series:
        if column not in out.columns:
            return pd.Series(default, index=out.index, dtype=float)
        return pd.to_numeric(out[column], errors="coerce").fillna(default)

    llm_effect = out["llm_news_direction"] * out["llm_news_relevance"] * out["llm_news_confidence"]
    out["composite_news_score"] = (out["lexical_news_score"] * 0.35 + llm_effect * 0.65).clip(-1, 1)
    out["long_score"] = numeric_column("long_score") + llm_effect.clip(lower=0) * 0.18
    out["short_score"] = numeric_column("short_score") + (-llm_effect).clip(lower=0) * 0.18
    out["selected_side"] = np.where(out["long_score"] >= out["short_score"], "LONG", "SHORT")
    alignment = np.where(out["selected_side"].eq("LONG"), llm_effect, -llm_effect)
    base_score = numeric_column("score")
    out["score"] = (base_score + alignment * 0.15 - out["llm_event_risk"] * 0.08).clip(0, 1).round(4)
    out["risk_penalty"] = (
        numeric_column("risk_penalty")
        + out["llm_event_risk"] * 0.10
    ).clip(0, 1)
    out["news_analysis_mode"] = np.where(out["llm_news_confidence"] > 0, "LLM + lexical NLP", "lexical NLP fallback")
    return out.sort_values("score", ascending=False).reset_index(drop=True)


def _capped_weights(strengths: pd.Series, gross_target: float, cap: float) -> pd.Series:
    strengths = strengths.clip(lower=0.001).astype(float)
    weights = pd.Series(0.0, index=strengths.index)
    remaining = float(gross_target)
    active = list(strengths.index)
    while active and remaining > 1e-8:
        active_strength = strengths.loc[active]
        allocation = active_strength / max(float(active_strength.sum()), 1e-9) * remaining
        capped = [idx for idx in active if weights.loc[idx] + allocation.loc[idx] >= cap]
        if not capped:
            weights.loc[active] += allocation
            break
        for idx in capped:
            room = max(0.0, cap - weights.loc[idx])
            weights.loc[idx] += room
            remaining -= room
            active.remove(idx)
    return weights.clip(lower=0.0, upper=cap)


def _transition_orders(current: int, target: int) -> list[tuple[str, int]]:
    if current == target:
        return [("HOLD", 0)]
    if current >= 0 and target >= 0:
        if current > 0 and target == 0:
            return [("SELL_TO_CLOSE", current)]
        return [("BUY_TO_OPEN", target - current)] if target > current else [("SELL_TO_REDUCE", current - target)]
    if current <= 0 and target <= 0:
        if current < 0 and target == 0:
            return [("BUY_TO_COVER", abs(current))]
        return [("SELL_SHORT", abs(target) - abs(current))] if abs(target) > abs(current) else [("BUY_TO_COVER", abs(current) - abs(target))]
    if current > 0 > target:
        return [("SELL_TO_CLOSE", current), ("SELL_SHORT", abs(target))]
    if current < 0 < target:
        return [("BUY_TO_COVER", abs(current)), ("BUY_TO_OPEN", target)]
    return [("HOLD", 0)]


def _risk_prices(side: str, price: float, atr_pct: float, profile: ClientRiskProfile) -> tuple[float, float, float]:
    clean_atr = float(np.clip(atr_pct if np.isfinite(atr_pct) else 0.03, 0.005, 0.20))
    stop_pct = float(np.clip(clean_atr * profile.stop_atr_multiple, profile.minimum_stop_pct, profile.maximum_stop_pct))
    take_pct = min(0.40, stop_pct * profile.take_profit_multiple)
    if side == "SHORT":
        return price * (1 + stop_pct), price * (1 - take_pct), stop_pct
    return price * (1 - stop_pct), price * (1 + take_pct), stop_pct


def build_client_trade_recommendations(
    plan: pd.DataFrame,
    opportunities: pd.DataFrame,
    portfolio_trades: pd.DataFrame,
    prices: dict[str, float],
    budget: float,
    holdings: dict[str, int] | None = None,
    risk_level: str = "MEDIUM",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convert six AI portfolio votes into a customer-specific paper order plan."""

    holdings = {str(k).upper(): int(v) for k, v in (holdings or {}).items() if int(v)}
    budget = float(budget)
    if budget <= 0:
        raise ValueError("Portfolio budget must be greater than zero.")
    profile = RISK_PROFILES.get(str(risk_level).upper(), RISK_PROFILES["MEDIUM"])
    learned = learn_portfolio_weights(portfolio_trades)
    if plan.empty or "symbol" not in plan.columns:
        return pd.DataFrame(), pd.DataFrame(), learned

    reliability = learned.set_index("portfolio")["adaptive_weight"].to_dict()
    opportunity_map = opportunities.set_index("symbol").to_dict(orient="index") if not opportunities.empty and "symbol" in opportunities.columns else {}
    candidates: list[dict[str, object]] = []
    for symbol, group in plan.groupby(plan["symbol"].astype(str).str.upper()):
        opp = opportunity_map.get(symbol, {})
        news_score = _finite_number(
            opp.get("composite_news_score", opp.get("news_score", 0.0)),
            _finite_number(opp.get("news_score", 0.0), 0.0),
        )
        ensemble_probability = _finite_number(opp.get("ensemble_probability", 0.5), 0.5)
        evolved_score = _finite_number(opp.get("evolved_score", 0.0), 0.0)
        atr_pct = _finite_number(opp.get("atr_pct", 0.03), 0.03)
        volatility = _finite_number(opp.get("volatility", 0.0), 0.0)
        regimes = _regime_labels(news_score, ensemble_probability, volatility, atr_pct)
        votes = []
        for row in group.itertuples(index=False):
            side = str(getattr(row, "side", "FLAT")).upper()
            direction = 1.0 if side == "LONG" else -1.0 if side == "SHORT" else 0.0
            portfolio = str(getattr(row, "portfolio", "AI Long/Short Portfolio"))
            score = _finite_number(getattr(row, "score", 0.0), 0.0)
            adaptive_weight, contextual_count = _contextual_portfolio_weight(
                portfolio_trades,
                portfolio,
                _finite_number(reliability.get(portfolio, 1.0), 1.0),
                regimes,
            )
            adaptive_weight = _finite_number(adaptive_weight, 1.0)
            votes.append((direction, score, adaptive_weight, portfolio, contextual_count))
        vote_total = sum(abs(direction * score * weight) for direction, score, weight, _, _ in votes)
        vote_net = sum(direction * score * weight for direction, score, weight, _, _ in votes)
        if vote_total <= 0:
            continue
        side = "LONG" if vote_net >= 0 else "SHORT"
        direction = 1.0 if side == "LONG" else -1.0
        consensus = abs(vote_net) / vote_total
        base_confidence = sum(score * weight for _, score, weight, _, _ in votes) / max(sum(weight for _, _, weight, _, _ in votes), 1e-9)
        news_alignment = direction * news_score
        model_alignment = direction * ((ensemble_probability - 0.5) * 2.0)
        evolved_alignment = direction * float(np.clip(evolved_score, -1, 1))
        confidence = _finite_number(
            np.clip(
                base_confidence * 0.42
                + consensus * 0.25
                + (0.5 + news_alignment / 2.0) * 0.12
                + (0.5 + model_alignment / 2.0) * 0.13
                + (0.5 + evolved_alignment / 2.0) * 0.08,
                0,
                1,
            ),
            0.0,
        )
        supporting = sorted({portfolio for vote_direction, _, _, portfolio, _ in votes if vote_direction == direction})
        contextual_samples = sum(count for _, _, _, _, count in votes)
        candidates.append(
            {
                "symbol": symbol,
                "side": side,
                "confidence": confidence,
                "portfolio_consensus": consensus,
                "base_portfolio_score": base_confidence,
                "supporting_portfolios": "; ".join(supporting),
                "supporting_portfolio_count": len(supporting),
                "contextual_learning_samples": contextual_samples,
                "news_score": news_score,
                "news_analysis_mode": str(opp.get("news_analysis_mode", "lexical NLP fallback")),
                "news_summary": str(opp.get("llm_news_summary", "") or ""),
                "ensemble_probability": ensemble_probability,
                "evolved_score": evolved_score,
                "atr_pct": atr_pct,
                "volatility": volatility,
                "news_regime": regimes[0],
                "trend_regime": regimes[1],
                "volatility_regime": regimes[2],
                "rationale": str(opp.get("rationale", group.iloc[0].get("rationale", "")) or ""),
            }
        )
    candidate_frame = pd.DataFrame(candidates)
    if candidate_frame.empty:
        candidate_frame = pd.DataFrame(
            columns=[
                "symbol",
                "side",
                "confidence",
                "portfolio_consensus",
                "base_portfolio_score",
                "supporting_portfolios",
                "supporting_portfolio_count",
                "contextual_learning_samples",
                "news_score",
                "news_analysis_mode",
                "news_summary",
                "ensemble_probability",
                "evolved_score",
                "atr_pct",
                "volatility",
                "news_regime",
                "trend_regime",
                "volatility_regime",
                "rationale",
            ]
        )
    else:
        candidate_frame["confidence"] = (
            pd.to_numeric(candidate_frame["confidence"], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
        candidate_frame = candidate_frame[candidate_frame["confidence"] >= profile.minimum_confidence]
        candidate_frame = candidate_frame.sort_values(
            ["confidence", "portfolio_consensus"], ascending=False
        ).head(profile.max_positions).copy()

    if not candidate_frame.empty:
        candidate_frame["strength"] = candidate_frame["confidence"] * (
            0.50 + candidate_frame["portfolio_consensus"] * 0.50
        )
        candidate_frame["target_weight"] = _capped_weights(
            candidate_frame["strength"],
            min(profile.target_gross_exposure, profile.max_leverage),
            profile.max_position_weight,
        )
    else:
        candidate_frame["strength"] = pd.Series(dtype=float)
        candidate_frame["target_weight"] = pd.Series(dtype=float)
    target_quantities: dict[str, int] = {}
    for idx, row in candidate_frame.iterrows():
        symbol = str(row["symbol"])
        price = float(prices.get(symbol, 0.0) or 0.0)
        if price <= 0:
            candidate_frame.loc[idx, "target_quantity"] = 0
            continue
        quantity = int((budget * float(row["target_weight"])) // price)
        signed_quantity = quantity if row["side"] == "LONG" else -quantity
        candidate_frame.loc[idx, "target_quantity"] = signed_quantity
        if quantity > 0:
            target_quantities[symbol] = signed_quantity

    target_notional = sum(abs(quantity) * float(prices.get(symbol, 0.0) or 0.0) for symbol, quantity in target_quantities.items())
    gross_exposure = target_notional / budget
    recommended_leverage = max(1.0, gross_exposure)
    candidate_lookup = (
        candidate_frame.set_index("symbol").to_dict(orient="index")
        if not candidate_frame.empty
        else {}
    )
    order_rows = []
    for symbol in sorted(set(target_quantities) | set(holdings)):
        current = int(holdings.get(symbol, 0))
        target = int(target_quantities.get(symbol, 0))
        price = float(prices.get(symbol, 0.0) or 0.0)
        if price <= 0:
            order_rows.append(
                {
                    "symbol": symbol,
                    "action": "REVIEW_NO_FRESH_PRICE",
                    "quantity": 0,
                    "current_quantity": current,
                    "target_quantity": current,
                    "reference_price": np.nan,
                    "target_weight": np.nan,
                    "confidence": 0.0,
                    "portfolio_consensus": 0.0,
                    "recommended_leverage": recommended_leverage,
                    "gross_exposure": gross_exposure,
                    "stop_loss": np.nan,
                    "take_profit": np.nan,
                    "supporting_portfolios": "",
                    "news_score": 0.0,
                    "news_analysis_mode": "unavailable",
                    "explanation": "No fresh price was available, so the existing position was not changed.",
                }
            )
            continue
        candidate = candidate_lookup.get(symbol, {})
        target_side = "LONG" if target > 0 else "SHORT" if target < 0 else "FLAT"
        stop_loss, take_profit, stop_pct = _risk_prices(
            target_side if target_side != "FLAT" else ("LONG" if current >= 0 else "SHORT"),
            price,
            float(candidate.get("atr_pct", 0.03) or 0.03),
            profile,
        )
        for action, quantity in _transition_orders(current, target):
            opening = action in {"BUY_TO_OPEN", "SELL_SHORT"}
            explanation = (
                f"{int(candidate.get('supporting_portfolio_count', 0) or 0)} AI portfolios support {target_side}; "
                f"performance-weighted consensus {float(candidate.get('portfolio_consensus', 0) or 0):.0%}; "
                f"news contribution {float(candidate.get('news_score', 0) or 0):+.2f}; "
                f"ensemble up probability {float(candidate.get('ensemble_probability', 0.5) or 0.5):.0%}."
                if candidate
                else "The current holding is outside the new AI target allocation, so the paper plan reduces it to zero."
            )
            order_rows.append(
                {
                    "symbol": symbol,
                    "action": action,
                    "quantity": int(quantity),
                    "current_quantity": current,
                    "target_quantity": target,
                    "reference_price": round(price, 4),
                    "estimated_notional": round(abs(quantity) * price, 2),
                    "target_weight": round(float(candidate.get("target_weight", 0.0) or 0.0), 4),
                    "confidence": round(float(candidate.get("confidence", 0.0) or 0.0), 4),
                    "portfolio_consensus": round(float(candidate.get("portfolio_consensus", 0.0) or 0.0), 4),
                    "recommended_leverage": round(min(profile.max_leverage, recommended_leverage), 3),
                    "gross_exposure": round(gross_exposure, 3),
                    "stop_loss": round(stop_loss, 4) if opening else np.nan,
                    "take_profit": round(take_profit, 4) if opening else np.nan,
                    "stop_distance_pct": round(stop_pct, 4) if opening else np.nan,
                    "supporting_portfolios": str(candidate.get("supporting_portfolios", "")),
                    "contextual_learning_samples": int(candidate.get("contextual_learning_samples", 0) or 0),
                    "news_score": round(float(candidate.get("news_score", 0.0) or 0.0), 4),
                    "news_analysis_mode": str(candidate.get("news_analysis_mode", "lexical NLP fallback")),
                    "news_summary": str(candidate.get("news_summary", "")),
                    "explanation": explanation + (
                        f" Similar-regime learning evidence: {int(candidate.get('contextual_learning_samples', 0) or 0)} closed trades."
                    ),
                    "risk_profile": profile.name,
                }
            )
    return pd.DataFrame(order_rows), candidate_frame.reset_index(drop=True), learned
