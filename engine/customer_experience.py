from __future__ import annotations

import math

import pandas as pd


PORTFOLIO_PROFILES = [
    ("AI Growth Portfolio", "Favors high-conviction long ideas with constructive momentum."),
    ("AI Defensive Portfolio", "Keeps exposure lower and favors cleaner risk/reward setups."),
    ("AI Long/Short Portfolio", "Can hold simulated long and short positions at the same time."),
    ("AI News-Driven Portfolio", "Prioritizes names where news and event tone changed the score."),
    ("AI Momentum Portfolio", "Prioritizes trend, breakout, and relative strength signals."),
    ("AI Risk-Control Portfolio", "Cuts size when volatility, disagreement, or drawdown risk rises."),
]


def build_notable_data_rows(watchlist_rows: pd.DataFrame, news_rows: pd.DataFrame) -> pd.DataFrame:
    if watchlist_rows.empty:
        return pd.DataFrame({"message": ["Run a watchlist scan to populate notable data."]})
    grouped = watchlist_rows.groupby("symbol", as_index=False).agg(
        bullish_agents=("target_position", lambda s: int((s == "LONG").sum())),
        bearish_agents=("target_position", lambda s: int((s == "SHORT").sum())),
        avg_confidence=("confidence", "mean"),
        news_score=("news_score", "mean"),
        evolved_score=("evolved_score", "mean"),
        evolved_decision=("evolved_decision", "first"),
        top_reason=("reason", "first"),
    )
    news_counts = pd.DataFrame()
    if not news_rows.empty and "symbol" in news_rows.columns:
        news_counts = news_rows.groupby("symbol", as_index=False).agg(latest_headlines=("title", "count"))
    if not news_counts.empty:
        grouped = grouped.merge(news_counts, on="symbol", how="left")
    else:
        grouped["latest_headlines"] = 0
    grouped["net_agent_bias"] = grouped["bullish_agents"] - grouped["bearish_agents"]
    grouped["alert_level"] = grouped.apply(_alert_level, axis=1)
    grouped["avg_confidence"] = grouped["avg_confidence"].round(3)
    grouped["news_score"] = grouped["news_score"].round(3)
    grouped["evolved_score"] = grouped["evolved_score"].round(4)
    cols = [
        "symbol",
        "alert_level",
        "net_agent_bias",
        "bullish_agents",
        "bearish_agents",
        "avg_confidence",
        "news_score",
        "evolved_score",
        "evolved_decision",
        "latest_headlines",
        "top_reason",
    ]
    return grouped[cols].sort_values(["alert_level", "avg_confidence"], ascending=[True, False])


def _alert_level(row: pd.Series) -> str:
    confidence = float(row.get("avg_confidence", 0) or 0)
    news_score = abs(float(row.get("news_score", 0) or 0))
    bias = abs(float(row.get("net_agent_bias", 0) or 0))
    if confidence >= 0.70 and (news_score >= 0.35 or bias >= 3):
        return "High"
    if confidence >= 0.60 or news_score >= 0.25 or bias >= 2:
        return "Watch"
    return "Normal"


def build_near_term_order_ideas(plan: pd.DataFrame, opportunities: pd.DataFrame) -> pd.DataFrame:
    source = plan if not plan.empty else opportunities
    if source.empty:
        return pd.DataFrame({"message": ["Build AI portfolio to generate near-term paper order ideas."]})
    rows = []
    for row in source.head(8).itertuples():
        side = getattr(row, "side", getattr(row, "selected_side", "FLAT"))
        score = float(getattr(row, "score", 0) or 0)
        symbol = getattr(row, "symbol", "")
        action = "Simulated Buy / Long" if side == "LONG" else "Simulated Sell Short" if side == "SHORT" else "Hold / No trade"
        order_type = "Limit order idea" if score < 0.72 else "Marketable limit idea"
        reason = getattr(row, "rationale", "")
        rows.append(
            {
                "symbol": symbol,
                "ai_recommended_action": action,
                "confidence_score": round(score, 3),
                "suggested_order_style": order_type,
                "portfolio_role": _portfolio_role(side, reason),
                "risk_note": _risk_note(score, side),
                "reason": reason,
            }
        )
    return pd.DataFrame(rows)


def _portfolio_role(side: str, reason: str) -> str:
    text = (reason or "").lower()
    if "news" in text or "sentiment" in text:
        return "News-driven tactical idea"
    if "breakout" in text or "momentum" in text or "trend" in text:
        return "Momentum allocation"
    if side == "SHORT":
        return "Hedge / downside expression"
    return "Core simulated allocation"


def _risk_note(score: float, side: str) -> str:
    if side == "SHORT":
        return "Short simulations can lose more than expected; keep small and review often."
    if score >= 0.75:
        return "High-conviction simulation, still requires stop and position sizing."
    return "Moderate signal; wait for confirmation or use smaller simulated size."


def build_named_portfolio_summaries(trades: pd.DataFrame, opportunities: pd.DataFrame) -> pd.DataFrame:
    rows = []
    open_trades = trades[trades["status"] == "OPEN"].copy() if not trades.empty and "status" in trades.columns else pd.DataFrame()
    for name, description in PORTFOLIO_PROFILES:
        relevant_trades = _filter_trades_for_profile(name, open_trades)
        relevant_opps = _filter_opps_for_profile(name, opportunities)
        rows.append(_summarize_profile(name, description, relevant_trades, relevant_opps))
    return pd.DataFrame(rows)


def _filter_trades_for_profile(name: str, trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return trades
    if "portfolio" in trades.columns:
        return trades[trades["portfolio"].fillna("").eq(name)]
    text = trades.get("agent", pd.Series([""] * len(trades))).fillna("").str.lower()
    if "Long/Short" in name:
        return trades
    if "News" in name:
        return trades[text.str.contains("news|sentiment", regex=True)]
    if "Momentum" in name or "Growth" in name:
        return trades[text.str.contains("momentum|breakout|trend", regex=True) | (trades["side"] == "LONG")]
    if "Defensive" in name or "Risk-Control" in name:
        return trades[(trades["score"].fillna(0) >= 0.65)]
    return trades


def _filter_opps_for_profile(name: str, opportunities: pd.DataFrame) -> pd.DataFrame:
    if opportunities.empty:
        return opportunities
    text = opportunities.get("best_agent", pd.Series([""] * len(opportunities))).fillna("").str.lower()
    if "Long/Short" in name:
        return opportunities
    if "News" in name:
        return opportunities[text.str.contains("news|sentiment", regex=True)]
    if "Momentum" in name or "Growth" in name:
        return opportunities[text.str.contains("momentum|breakout|trend", regex=True) | (opportunities["selected_side"] == "LONG")]
    if "Defensive" in name or "Risk-Control" in name:
        return opportunities[(opportunities["score"].fillna(0) >= 0.65)]
    return opportunities


def _summarize_profile(name: str, description: str, trades: pd.DataFrame, opportunities: pd.DataFrame) -> dict[str, object]:
    if trades.empty:
        direction = _direction_from_opportunities(opportunities)
        ai_view = opportunities.head(1)["rationale"].iloc[0] if not opportunities.empty and "rationale" in opportunities else "Waiting for portfolio build."
        return {
            "portfolio": name,
            "current_holdings": 0,
            "long_short_direction": direction,
            "entry_value": "$0.00",
            "current_value": "$0.00",
            "unrealized_pnl": "$0.00",
            "realized_pnl": "$0.00",
            "win_rate": "n/a",
            "max_drawdown": "n/a",
            "sharpe_like_score": "n/a",
            "recent_7d": "waiting",
            "recent_30d": "waiting",
            "ai_current_view": ai_view,
            "profile": description,
        }
    unrealized = float(trades["unrealized_pnl"].fillna(0).sum())
    realized = float(trades["realized_pnl"].fillna(0).sum())
    entry_value = float((trades["entry_price"] * trades["quantity"]).fillna(0).sum())
    current_value = float((trades["current_price"] * trades["quantity"]).fillna(0).sum())
    returns = trades["return_pct"].fillna(0).astype(float)
    win_rate = float((returns > 0).mean()) if len(returns) else math.nan
    drawdown = float(min(0.0, returns.min())) if len(returns) else math.nan
    sharpe_like = float(returns.mean() / returns.std()) if len(returns) > 1 and returns.std() else math.nan
    long_count = int((trades["side"] == "LONG").sum())
    short_count = int((trades["side"] == "SHORT").sum())
    direction = f"{long_count} long / {short_count} short"
    return {
        "portfolio": name,
        "current_holdings": int(len(trades)),
        "long_short_direction": direction,
        "entry_value": f"${entry_value:.2f}",
        "current_value": f"${current_value:.2f}",
        "unrealized_pnl": f"${unrealized:.2f}",
        "realized_pnl": f"${realized:.2f}",
        "win_rate": f"{win_rate:.1%}" if not math.isnan(win_rate) else "n/a",
        "max_drawdown": f"{drawdown:.1%}" if not math.isnan(drawdown) else "n/a",
        "sharpe_like_score": f"{sharpe_like:.2f}" if not math.isnan(sharpe_like) else "n/a",
        "recent_7d": "mark-to-market",
        "recent_30d": "mark-to-market",
        "ai_current_view": trades.head(1)["rationale"].iloc[0] if "rationale" in trades else description,
        "profile": description,
    }


def _direction_from_opportunities(opportunities: pd.DataFrame) -> str:
    if opportunities.empty or "selected_side" not in opportunities:
        return "waiting"
    longs = int((opportunities["selected_side"] == "LONG").sum())
    shorts = int((opportunities["selected_side"] == "SHORT").sum())
    return f"{longs} long candidates / {shorts} short candidates"
