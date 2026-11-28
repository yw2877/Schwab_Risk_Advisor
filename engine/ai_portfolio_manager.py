from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from engine.margin_simulator import MarginConfig, classify_borrow, ensure_margin_trade_columns


PORTFOLIO_FILE = Path("data/ai_portfolio_trades.csv")

CONTEXT_COLUMNS = [
    "news_score",
    "ensemble_probability",
    "evolved_score",
    "atr_pct",
    "volatility",
    "news_regime",
    "trend_regime",
    "volatility_regime",
    "news_analysis_mode",
]


@dataclass
class PortfolioConfig:
    capital: float = 100_000.0
    max_positions: int = 8
    max_position_pct: float = 0.12
    long_short_gross_limit: float = 0.80
    allow_short: bool = True
    min_score: float = 0.58
    account_type: str = "REG_T"
    max_leverage: float = 2.0


def empty_portfolio_trades() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "trade_id",
            "created_at",
            "portfolio",
            "symbol",
            "side",
            "agent",
            "quantity",
            "entry_price",
            "current_price",
            "target_weight",
            "notional",
            "status",
            "unrealized_pnl",
            "realized_pnl",
            "return_pct",
            "score",
            "rationale",
            "exit_reason",
            "borrow_class",
            "borrow_rate",
            "maintenance_rate",
            *CONTEXT_COLUMNS,
            "closed_at",
            "exit_price",
        ]
    )


def read_portfolio_trades() -> pd.DataFrame:
    if not PORTFOLIO_FILE.exists():
        return empty_portfolio_trades()
    df = pd.read_csv(PORTFOLIO_FILE)
    if "portfolio" not in df.columns:
        df["portfolio"] = "Legacy AI Portfolio"
    for column in empty_portfolio_trades().columns:
        if column not in df.columns:
            df[column] = "" if column in {"news_regime", "trend_regime", "volatility_regime", "news_analysis_mode"} else pd.NA
    for col in ["quantity", "entry_price", "current_price", "target_weight", "notional", "unrealized_pnl", "realized_pnl", "return_pct", "score", "news_score", "ensemble_probability", "evolved_score", "atr_pct", "volatility"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["trade_id", "created_at", "portfolio", "symbol", "side", "agent", "status", "rationale", "exit_reason", "borrow_class", "news_regime", "trend_regime", "volatility_regime", "news_analysis_mode", "closed_at"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(object)
    return ensure_margin_trade_columns(df)


def save_portfolio_trades(df: pd.DataFrame) -> None:
    PORTFOLIO_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PORTFOLIO_FILE, index=False)


def _append_trade_rows(trades: pd.DataFrame, rows: list[dict[str, object]]) -> pd.DataFrame:
    if not rows:
        return trades
    incoming = pd.DataFrame(rows)
    if trades.empty:
        return incoming
    incoming = incoming.drop(columns=[column for column in incoming.columns if incoming[column].isna().all()])
    return pd.concat([trades, incoming], ignore_index=True)


def start_new_portfolio_run(plan: pd.DataFrame, prices: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    now = datetime.now().isoformat(timespec="seconds")
    trades = read_portfolio_trades()
    events = []
    if not trades.empty and "portfolio" in trades.columns and "status" in trades.columns:
        current_profiles = {
            "AI Growth Portfolio",
            "AI Defensive Portfolio",
            "AI Long/Short Portfolio",
            "AI News-Driven Portfolio",
            "AI Momentum Portfolio",
            "AI Risk-Control Portfolio",
        }
        close_mask = trades["status"].eq("OPEN") & trades["portfolio"].isin(current_profiles)
        for idx, trade in trades[close_mask].iterrows():
            entry_price = float(trade.get("entry_price", 0.0) or 0.0)
            exit_price = float(prices.get(str(trade["symbol"]), trade.get("current_price", entry_price)) or entry_price)
            direction = 1.0 if str(trade.get("side", "LONG")).upper() == "LONG" else -1.0
            realized = (exit_price - entry_price) * float(trade.get("quantity", 0.0) or 0.0) * direction
            trades.loc[idx, "status"] = "CLOSED"
            trades.loc[idx, "current_price"] = exit_price
            trades.loc[idx, "exit_price"] = exit_price
            trades.loc[idx, "closed_at"] = now
            trades.loc[idx, "exit_reason"] = f"Closed when a new AI portfolio run started at {now}."
            trades.loc[idx, "realized_pnl"] = realized
            trades.loc[idx, "return_pct"] = ((exit_price / entry_price) - 1.0) * direction if entry_price > 0 else 0.0
            trades.loc[idx, "unrealized_pnl"] = 0.0
            events.append({"portfolio": trade["portfolio"], "symbol": trade["symbol"], "event": "closed_previous_run", "side": trade["side"]})
    new_rows = []
    if not plan.empty:
        for row in plan.itertuples():
            entry_price = float(prices.get(str(row.symbol), row.entry_price))
            new_rows.append(
                {
                    "trade_id": str(uuid4()),
                    "created_at": now,
                    "portfolio": row.portfolio,
                    "symbol": row.symbol,
                    "side": row.side,
                    "agent": row.agent,
                    "quantity": row.quantity,
                    "entry_price": entry_price,
                    "current_price": entry_price,
                    "target_weight": row.target_weight,
                    "notional": round(float(row.quantity) * entry_price, 2),
                    "status": "OPEN",
                    "unrealized_pnl": 0.0,
                    "realized_pnl": 0.0,
                    "return_pct": 0.0,
                    "score": row.score,
                    "rationale": row.rationale,
                    "exit_reason": "",
                    "borrow_class": getattr(row, "borrow_class", "EASY"),
                    "borrow_rate": getattr(row, "borrow_rate", 0.0),
                    "maintenance_rate": getattr(row, "maintenance_rate", 0.25),
                    **{column: getattr(row, column, "" if column.endswith("regime") or column == "news_analysis_mode" else 0.0) for column in CONTEXT_COLUMNS},
                    "closed_at": "",
                    "exit_price": pd.NA,
                }
            )
            events.append({"portfolio": row.portfolio, "symbol": row.symbol, "event": "opened_new_run", "side": row.side})
    if new_rows:
        trades = _append_trade_rows(trades, new_rows)
    save_portfolio_trades(trades)
    return trades, pd.DataFrame(events)


def score_watchlist_opportunities(agent_rows: pd.DataFrame) -> pd.DataFrame:
    if agent_rows.empty:
        return pd.DataFrame()
    rows = []
    for symbol, group in agent_rows.groupby("symbol"):
        long_group = group[group["target_position"] == "LONG"]
        short_group = group[group["target_position"] == "SHORT"]
        flat_group = group[group["target_position"] == "FLAT"]
        long_score = float(long_group["confidence"].mean()) if not long_group.empty else 0.0
        short_score = float(short_group["confidence"].mean()) if not short_group.empty else 0.0
        evolved_score = float(group["evolved_score"].mean()) if "evolved_score" in group.columns else 0.0
        evolved_decision = str(group["evolved_decision"].iloc[0]) if "evolved_decision" in group.columns and len(group) else "NEUTRAL / HOLD"
        if "BULLISH" in evolved_decision:
            long_score += min(0.20, max(0.0, evolved_score))
        elif "BEARISH" in evolved_decision:
            short_score += min(0.20, max(0.0, abs(evolved_score)))
        risk_penalty = 0.04 * len(flat_group[flat_group["action"].eq("REDUCE_RISK")])
        direction = "LONG" if long_score >= short_score else "SHORT"
        raw_score = max(long_score, short_score)
        agreement = max(len(long_group), len(short_group)) / max(1, len(group))
        news_score = float(pd.to_numeric(group.get("news_score", pd.Series([0.0])), errors="coerce").fillna(0.0).mean())
        news_alignment = news_score if direction == "LONG" else -news_score
        score = raw_score * 0.66 + agreement * 0.25 + news_alignment * 0.12 - risk_penalty
        best_group = long_group if direction == "LONG" else short_group
        if best_group.empty:
            best_agent = "No active agent"
            rationale = "No long/short agent produced an actionable signal."
        else:
            best_row = best_group.sort_values("confidence", ascending=False).iloc[0]
            best_agent = str(best_row["agent"] if "agent" in best_row else best_row["strategy"])
            rationale = str(best_row["reason"])
        rows.append(
            {
                "symbol": symbol,
                "selected_side": direction,
                "score": round(max(0.0, min(1.0, score)), 3),
                "long_score": round(long_score, 3),
                "short_score": round(short_score, 3),
                "agent_agreement": round(agreement, 3),
                "risk_penalty": round(risk_penalty, 3),
                "news_score": round(news_score, 4),
                "ensemble_probability": round(
                    float(pd.to_numeric(group.get("ensemble_probability", pd.Series([0.5])), errors="coerce").fillna(0.5).mean()),
                    4,
                ),
                "atr_pct": round(
                    float(pd.to_numeric(group.get("atr_pct", pd.Series([0.03])), errors="coerce").fillna(0.03).mean()),
                    5,
                ),
                "volatility": round(
                    float(pd.to_numeric(group.get("volatility", pd.Series([0.0])), errors="coerce").fillna(0.0).mean()),
                    5,
                ),
                "news_headlines": str(group["news_headlines"].dropna().iloc[0]) if "news_headlines" in group and not group["news_headlines"].dropna().empty else "",
                "news_keywords": str(group["news_keywords"].dropna().iloc[0]) if "news_keywords" in group and not group["news_keywords"].dropna().empty else "",
                "news_count": int(float(pd.to_numeric(group.get("news_count", pd.Series([0])), errors="coerce").fillna(0).max())),
                "market_source": str(group["market_source"].dropna().iloc[0]) if "market_source" in group and not group["market_source"].dropna().empty else "",
                "evolved_score": round(evolved_score, 4),
                "evolved_decision": evolved_decision,
                "best_agent": best_agent,
                "rationale": rationale,
            }
        )
    return pd.DataFrame(rows).sort_values("score", ascending=False)


def _regime_labels(news_score: float, ensemble_probability: float, volatility: float, atr_pct: float) -> tuple[str, str, str]:
    news_regime = "POSITIVE" if news_score >= 0.20 else "NEGATIVE" if news_score <= -0.20 else "NEUTRAL"
    trend_regime = "BULLISH" if ensemble_probability >= 0.58 else "BEARISH" if ensemble_probability <= 0.42 else "MIXED"
    risk_level = max(abs(float(volatility or 0.0)), abs(float(atr_pct or 0.0)))
    volatility_regime = "HIGH" if risk_level >= 0.055 else "LOW" if risk_level <= 0.020 else "NORMAL"
    return news_regime, trend_regime, volatility_regime


def build_portfolio_plan(opportunities: pd.DataFrame, prices: dict[str, float], config: PortfolioConfig, portfolio_name: str = "AI Long/Short Portfolio") -> pd.DataFrame:
    if opportunities.empty:
        return pd.DataFrame()
    usable = opportunities[opportunities["score"] >= config.min_score].copy()
    if not config.allow_short:
        usable = usable[usable["selected_side"] == "LONG"]
    usable = usable.head(config.max_positions).copy()
    if usable.empty:
        return usable

    score_sum = float(usable["score"].sum())
    margin_config = MarginConfig(
        starting_equity=config.capital,
        account_type=config.account_type,
        max_leverage=config.max_leverage,
        initial_long_rate=0.25 if str(config.account_type).upper() == "PORTFOLIO_MARGIN" else 0.50,
        initial_short_rate=0.30 if str(config.account_type).upper() == "PORTFOLIO_MARGIN" else 0.50,
    )
    gross_target = min(float(config.long_short_gross_limit), margin_config.effective_max_leverage)
    rows = []
    for row in usable.itertuples():
        price = float(prices.get(row.symbol, 0))
        if price <= 0:
            continue
        raw_weight = float(row.score) / score_sum * gross_target
        target_weight = min(config.max_position_pct, raw_weight)
        notional = config.capital * target_weight
        quantity = max(1, int(notional // price))
        borrow_class, borrow_rate, maintenance_rate = classify_borrow(
            row.symbol,
            price,
            requested_class="AUTO",
            config=margin_config,
        )
        if row.selected_side == "SHORT" and borrow_class == "UNAVAILABLE":
            continue
        news_score = float(getattr(row, "composite_news_score", getattr(row, "news_score", 0.0)) or 0.0)
        ensemble_probability = float(getattr(row, "ensemble_probability", 0.5) or 0.5)
        evolved_score = float(getattr(row, "evolved_score", 0.0) or 0.0)
        atr_pct = float(getattr(row, "atr_pct", 0.03) or 0.03)
        volatility = float(getattr(row, "volatility", 0.0) or 0.0)
        news_regime, trend_regime, volatility_regime = _regime_labels(
            news_score,
            ensemble_probability,
            volatility,
            atr_pct,
        )
        rows.append(
            {
                "portfolio": portfolio_name,
                "symbol": row.symbol,
                "side": row.selected_side,
                "target_weight": round(target_weight, 4),
                "notional": round(quantity * price, 2),
                "quantity": quantity,
                "entry_price": round(price, 4),
                "score": row.score,
                "agent": row.best_agent,
                "rationale": row.rationale,
                "borrow_class": borrow_class if row.selected_side == "SHORT" else "N/A",
                "borrow_rate": borrow_rate if row.selected_side == "SHORT" else 0.0,
                "maintenance_rate": maintenance_rate if row.selected_side == "SHORT" else margin_config.maintenance_long_rate,
                "news_score": round(news_score, 4),
                "ensemble_probability": round(ensemble_probability, 4),
                "evolved_score": round(evolved_score, 4),
                "atr_pct": round(atr_pct, 5),
                "volatility": round(volatility, 5),
                "news_regime": news_regime,
                "trend_regime": trend_regime,
                "volatility_regime": volatility_regime,
                "news_analysis_mode": str(getattr(row, "news_analysis_mode", "lexical NLP fallback")),
            }
        )
    return pd.DataFrame(rows)


def _profile_opportunities(name: str, opportunities: pd.DataFrame, config: PortfolioConfig) -> pd.DataFrame:
    if opportunities.empty:
        return opportunities
    out = opportunities.copy()
    agent_text = out.get("best_agent", pd.Series([""] * len(out))).fillna("").str.lower()
    reason_text = out.get("rationale", pd.Series([""] * len(out))).fillna("").str.lower()
    if name == "AI Growth Portfolio":
        out = out[out["selected_side"].eq("LONG")].copy()
        if not out.empty:
            out["score"] = (out["score"].astype(float) * 0.65 + out.get("long_score", 0).astype(float) * 0.35).clip(0, 1)
        out = out.sort_values(["score", "long_score"], ascending=False)
    elif name == "AI Defensive Portfolio":
        out = out[out["selected_side"].eq("LONG")].copy()
        if not out.empty:
            out["score"] = (
                out["score"].astype(float) * 0.45
                + out.get("agent_agreement", 0).astype(float) * 0.35
                - out.get("risk_penalty", 0).astype(float) * 1.50
            ).clip(0, 1)
        out = out.sort_values(["risk_penalty", "score"], ascending=[True, False])
    elif name == "AI Long/Short Portfolio":
        out = out.sort_values(["score", "agent_agreement"], ascending=False)
    elif name == "AI News-Driven Portfolio":
        filtered = out[agent_text.str.contains("news|sentiment", regex=True) | reason_text.str.contains("news|sentiment", regex=True)]
        out = filtered.copy() if not filtered.empty else out.copy()
        news_column = "composite_news_score" if "composite_news_score" in out else "news_score"
        if news_column in out:
            directional_news = np.where(out["selected_side"].eq("LONG"), out[news_column].astype(float), -out[news_column].astype(float))
            out["score"] = (out["score"].astype(float) * 0.45 + np.clip(directional_news, 0, 1) * 0.55).clip(0, 1)
            out = out.assign(_directional_news=directional_news).sort_values(["_directional_news", "score"], ascending=False).drop(columns=["_directional_news"])
        else:
            out = out.sort_values("score", ascending=False)
    elif name == "AI Momentum Portfolio":
        filtered = out[agent_text.str.contains("momentum|breakout|trend", regex=True) | reason_text.str.contains("momentum|breakout|trend|adx|macd|vwap", regex=True)]
        out = filtered.copy() if not filtered.empty else out.copy()
        if "long_score" in out and "short_score" in out:
            out["score"] = (out["score"].astype(float) * 0.50 + np.maximum(out["long_score"].astype(float), out["short_score"].astype(float)) * 0.50).clip(0, 1)
        out = out.sort_values("score", ascending=False)
    elif name == "AI Risk-Control Portfolio":
        out = out.sort_values(["risk_penalty", "agent_agreement", "score"], ascending=[True, False, False])
    return out


def build_profile_portfolio_plans(opportunities: pd.DataFrame, prices: dict[str, float], config: PortfolioConfig) -> pd.DataFrame:
    profiles = [
        "AI Growth Portfolio",
        "AI Defensive Portfolio",
        "AI Long/Short Portfolio",
        "AI News-Driven Portfolio",
        "AI Momentum Portfolio",
        "AI Risk-Control Portfolio",
    ]
    plans = []
    for profile in profiles:
        profile_config = PortfolioConfig(
            capital=config.capital,
            max_positions=max(1, config.max_positions),
            max_position_pct=min(config.max_position_pct, 0.10 if profile in {"AI Defensive Portfolio", "AI Risk-Control Portfolio"} else config.max_position_pct),
            long_short_gross_limit=min(config.long_short_gross_limit, 0.50 if profile in {"AI Defensive Portfolio", "AI Risk-Control Portfolio"} else config.long_short_gross_limit),
            allow_short=config.allow_short and profile in {"AI Long/Short Portfolio", "AI News-Driven Portfolio", "AI Momentum Portfolio"},
            min_score=max(0.30, config.min_score - (0.08 if profile in {"AI Defensive Portfolio", "AI Risk-Control Portfolio"} else 0.0)),
            account_type=config.account_type,
            max_leverage=config.max_leverage,
        )
        profile_opps = _profile_opportunities(profile, opportunities, profile_config)
        plan = build_portfolio_plan(profile_opps, prices, profile_config, profile)
        if not plan.empty:
            plans.append(plan)
    return pd.concat(plans, ignore_index=True) if plans else pd.DataFrame()


def mark_portfolio_to_market(trades: pd.DataFrame, prices: dict[str, float]) -> pd.DataFrame:
    if trades.empty:
        return trades
    out = trades.copy()
    if "portfolio" not in out.columns:
        out["portfolio"] = "Legacy AI Portfolio"
    open_mask = out["status"] == "OPEN"
    for idx, row in out[open_mask].iterrows():
        price = prices.get(str(row["symbol"]))
        if price is None:
            continue
        direction = 1 if row["side"] == "LONG" else -1
        out.loc[idx, "current_price"] = price
        out.loc[idx, "unrealized_pnl"] = (price - float(row["entry_price"])) * float(row["quantity"]) * direction
        out.loc[idx, "return_pct"] = (price / float(row["entry_price"]) - 1) * direction
    return out


def apply_portfolio_plan(plan: pd.DataFrame, prices: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    now = datetime.now().isoformat(timespec="seconds")
    trades = mark_portfolio_to_market(read_portfolio_trades(), prices)
    events = []

    if not plan.empty and "portfolio" not in plan.columns:
        plan = plan.copy()
        plan["portfolio"] = "AI Long/Short Portfolio"
    target_portfolios = set(plan["portfolio"].dropna().astype(str)) if not plan.empty and "portfolio" in plan.columns else set()
    desired = {(row.portfolio, row.symbol, row.side) for row in plan.itertuples()} if not plan.empty else set()
    plan_by_key = {(row.portfolio, row.symbol, row.side): row for row in plan.itertuples()} if not plan.empty else {}
    for idx, trade in trades[trades["status"] == "OPEN"].iterrows():
        portfolio = str(trade.get("portfolio", "Legacy AI Portfolio"))
        if target_portfolios and portfolio not in target_portfolios:
            continue
        key = (portfolio, trade["symbol"], trade["side"])
        if key in desired:
            target = plan_by_key[key]
            for col in ["agent", "quantity", "target_weight", "notional", "score", "rationale", "borrow_class", "borrow_rate", "maintenance_rate", *CONTEXT_COLUMNS]:
                trades.loc[idx, col] = getattr(target, col)
            events.append({"portfolio": portfolio, "symbol": trade["symbol"], "event": "rebalanced", "side": trade["side"]})
            continue
        price = prices.get(str(trade["symbol"]), float(trade["current_price"]))
        direction = 1 if trade["side"] == "LONG" else -1
        realized = (price - float(trade["entry_price"])) * float(trade["quantity"]) * direction
        trades.loc[idx, "status"] = "CLOSED"
        trades.loc[idx, "current_price"] = price
        trades.loc[idx, "exit_reason"] = "AI portfolio manager removed this position from the current allocation."
        trades.loc[idx, "realized_pnl"] = realized
        trades.loc[idx, "unrealized_pnl"] = 0.0
        trades.loc[idx, "return_pct"] = (price / float(trade["entry_price"]) - 1) * direction
        events.append({"portfolio": portfolio, "symbol": trade["symbol"], "event": "closed", "side": trade["side"]})

    open_keys = {(row.get("portfolio", "Legacy AI Portfolio"), row["symbol"], row["side"]) for _, row in trades[trades["status"] == "OPEN"].iterrows()}
    new_rows = []
    for row in plan.itertuples():
        key = (row.portfolio, row.symbol, row.side)
        if key in open_keys:
            continue
        new_rows.append(
            {
                "trade_id": str(uuid4()),
                "created_at": now,
                "portfolio": row.portfolio,
                "symbol": row.symbol,
                "side": row.side,
                "agent": row.agent,
                "quantity": row.quantity,
                "entry_price": row.entry_price,
                "current_price": row.entry_price,
                "target_weight": row.target_weight,
                "notional": row.notional,
                "status": "OPEN",
                "unrealized_pnl": 0.0,
                "realized_pnl": 0.0,
                "return_pct": 0.0,
                "score": row.score,
                "rationale": row.rationale,
                "exit_reason": "",
                "borrow_class": getattr(row, "borrow_class", "EASY"),
                "borrow_rate": getattr(row, "borrow_rate", 0.0),
                "maintenance_rate": getattr(row, "maintenance_rate", 0.25),
                **{column: getattr(row, column, "" if column.endswith("regime") or column == "news_analysis_mode" else 0.0) for column in CONTEXT_COLUMNS},
                "closed_at": "",
                "exit_price": pd.NA,
            }
        )
        events.append({"portfolio": row.portfolio, "symbol": row.symbol, "event": "opened", "side": row.side})

    if new_rows:
        trades = _append_trade_rows(trades, new_rows)
    trades = mark_portfolio_to_market(trades, prices)
    save_portfolio_trades(trades)
    return trades, pd.DataFrame(events)


def summarize_portfolio(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame([{"metric": "Open Positions", "value": "0"}, {"metric": "Total P&L", "value": "$0.00"}])
    realized = float(trades["realized_pnl"].fillna(0).sum())
    unrealized = float(trades["unrealized_pnl"].fillna(0).sum())
    open_count = int((trades["status"] == "OPEN").sum())
    gross = float(trades.loc[trades["status"] == "OPEN", "notional"].fillna(0).sum())
    return pd.DataFrame(
        [
            {"metric": "Open Positions", "value": str(open_count)},
            {"metric": "Gross Exposure", "value": f"${gross:.2f}"},
            {"metric": "Realized P&L", "value": f"${realized:.2f}"},
            {"metric": "Unrealized P&L", "value": f"${unrealized:.2f}"},
            {"metric": "Total P&L", "value": f"${realized + unrealized:.2f}"},
        ]
    )
