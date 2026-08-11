from __future__ import annotations

import math

import pandas as pd


def validation_kpis(paper_trades: pd.DataFrame, portfolio_trades: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    closed_paper = _closed(paper_trades, "status")
    closed_portfolio = _closed(portfolio_trades, "status")
    resolved = predictions[predictions["status"] == "resolved"] if not predictions.empty and "status" in predictions else pd.DataFrame()
    paper_pnl = _sum_col(paper_trades, "realized_pnl") + _sum_col(paper_trades, "unrealized_pnl")
    portfolio_pnl = _sum_col(portfolio_trades, "realized_pnl") + _sum_col(portfolio_trades, "unrealized_pnl")
    paper_win = _win_rate(closed_paper, "realized_pnl")
    model_accuracy = float(resolved["correct"].mean()) if not resolved.empty and "correct" in resolved else math.nan
    rows = [
        {"metric": "Paper Trade P&L", "value": _money(paper_pnl), "note": "All AI agent paper trades, realized plus unrealized."},
        {"metric": "AI Portfolio P&L", "value": _money(portfolio_pnl), "note": "AI portfolio manager paper positions."},
        {"metric": "Paper Win Rate", "value": _pct(paper_win), "note": f"{len(closed_paper)} closed paper trades."},
        {"metric": "Resolved Model Accuracy", "value": _pct(model_accuracy), "note": f"{len(resolved)} resolved evolution predictions."},
        {"metric": "Open Paper Positions", "value": str(_open_count(paper_trades)), "note": "Current simulated agent exposure."},
        {"metric": "Open Portfolio Positions", "value": str(_open_count(portfolio_trades)), "note": "Current simulated portfolio exposure."},
    ]
    return pd.DataFrame(rows)


def paper_agent_validation(paper_trades: pd.DataFrame) -> pd.DataFrame:
    if paper_trades.empty or "strategy" not in paper_trades:
        return pd.DataFrame({"message": ["No paper agent trades yet. Run AI paper trading to build validation history."]})
    rows = []
    for agent, group in paper_trades.groupby("strategy"):
        closed = _closed(group, "status")
        returns = closed["return_pct"].fillna(0).astype(float) if "return_pct" in closed else pd.Series(dtype=float)
        rows.append(
            {
                "agent": agent,
                "open_trades": _open_count(group),
                "closed_trades": len(closed),
                "win_rate": _pct(_win_rate(closed, "realized_pnl")),
                "realized_pnl": _money(_sum_col(closed, "realized_pnl")),
                "avg_return": _pct(float(returns.mean()) if len(returns) else math.nan),
                "max_drawdown_like": _pct(float(min(0, returns.min())) if len(returns) else math.nan),
                "validation_status": "learning" if len(closed) < 10 else "tracked",
            }
        )
    return pd.DataFrame(rows).sort_values(["validation_status", "realized_pnl"])


def portfolio_validation(portfolio_trades: pd.DataFrame) -> pd.DataFrame:
    if portfolio_trades.empty:
        return pd.DataFrame({"message": ["No AI portfolio paper trades yet. Build and apply a portfolio plan first."]})
    open_trades = portfolio_trades[portfolio_trades["status"] == "OPEN"] if "status" in portfolio_trades else pd.DataFrame()
    closed = _closed(portfolio_trades, "status")
    rows = [
        {
            "area": "Exposure",
            "metric": "Open positions",
            "value": str(len(open_trades)),
            "note": "Current paper portfolio holdings.",
        },
        {
            "area": "Exposure",
            "metric": "Gross notional",
            "value": _money(_sum_col(open_trades, "notional")),
            "note": "Simulated market exposure.",
        },
        {
            "area": "Performance",
            "metric": "Total P&L",
            "value": _money(_sum_col(portfolio_trades, "realized_pnl") + _sum_col(portfolio_trades, "unrealized_pnl")),
            "note": "Realized plus unrealized paper P&L.",
        },
        {
            "area": "Performance",
            "metric": "Closed win rate",
            "value": _pct(_win_rate(closed, "realized_pnl")),
            "note": f"{len(closed)} closed portfolio trades.",
        },
    ]
    return pd.DataFrame(rows)


def evolution_validation(predictions: pd.DataFrame, registry: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame({"message": ["No evolution prediction memory yet. Run AI intelligence or evolution cycles first."]})
    resolved = predictions[predictions["status"] == "resolved"] if "status" in predictions else pd.DataFrame()
    if resolved.empty:
        return pd.DataFrame({"message": ["Evolution predictions exist, but none have reached their validation horizon yet."]})
    rows = []
    for model, group in resolved.groupby("model_name"):
        returns = group["realized_return"].fillna(0).astype(float)
        reg = registry[registry["model_name"] == model] if not registry.empty and "model_name" in registry else pd.DataFrame()
        rows.append(
            {
                "model": model,
                "resolved_predictions": len(group),
                "accuracy": _pct(float(group["correct"].mean())),
                "avg_realized_return": _pct(float(returns.mean())),
                "weight": _pct(float(reg["weight"].iloc[0]) if not reg.empty and "weight" in reg else math.nan),
                "status": reg["status"].iloc[0] if not reg.empty and "status" in reg else "tracked",
            }
        )
    return pd.DataFrame(rows).sort_values("resolved_predictions", ascending=False)


def validation_events(paper_trades: pd.DataFrame, portfolio_trades: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not paper_trades.empty:
        for row in paper_trades.itertuples():
            time_value = getattr(row, "exit_time", "") if getattr(row, "status", "") == "CLOSED" else getattr(row, "entry_time", "")
            pnl = float(getattr(row, "realized_pnl", 0) or 0) + float(getattr(row, "unrealized_pnl", 0) or 0)
            rows.append({"time": time_value, "source": "AI Agent", "label": getattr(row, "strategy", ""), "pnl": pnl})
    if not portfolio_trades.empty:
        for row in portfolio_trades.itertuples():
            pnl = float(getattr(row, "realized_pnl", 0) or 0) + float(getattr(row, "unrealized_pnl", 0) or 0)
            rows.append({"time": getattr(row, "created_at", ""), "source": "AI Portfolio", "label": getattr(row, "symbol", ""), "pnl": pnl})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    frame = frame.dropna(subset=["time"]).sort_values("time")
    frame["cumulative_pnl"] = frame["pnl"].cumsum()
    return frame


def _closed(frame: pd.DataFrame, status_col: str) -> pd.DataFrame:
    if frame.empty or status_col not in frame:
        return pd.DataFrame()
    return frame[frame[status_col] == "CLOSED"].copy()


def _open_count(frame: pd.DataFrame) -> int:
    if frame.empty or "status" not in frame:
        return 0
    return int((frame["status"] == "OPEN").sum())


def _sum_col(frame: pd.DataFrame, col: str) -> float:
    if frame.empty or col not in frame:
        return 0.0
    return float(frame[col].fillna(0).sum())


def _win_rate(frame: pd.DataFrame, pnl_col: str) -> float:
    if frame.empty or pnl_col not in frame:
        return math.nan
    return float((frame[pnl_col].fillna(0) > 0).mean())


def _money(value: float) -> str:
    return f"${value:,.2f}"


def _pct(value: float) -> str:
    if value is None or math.isnan(float(value)):
        return "n/a"
    return f"{float(value):.1%}"
