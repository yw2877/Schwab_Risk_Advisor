from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

import engine.ai_portfolio_manager as portfolio_manager
from engine.adaptive_recommendation import (
    PORTFOLIO_NAMES,
    build_client_trade_recommendations,
    learn_portfolio_weights,
    merge_llm_news_signals,
    parse_holdings,
)


def sample_plan() -> pd.DataFrame:
    rows = []
    for portfolio in PORTFOLIO_NAMES[:3]:
        rows.append(
            {
                "portfolio": portfolio,
                "symbol": "AAPL",
                "side": "LONG",
                "score": 0.84,
                "entry_price": 100.0,
                "rationale": "Constructive trend and portfolio agreement.",
            }
        )
    for portfolio in PORTFOLIO_NAMES[3:]:
        rows.append(
            {
                "portfolio": portfolio,
                "symbol": "TSLA",
                "side": "SHORT",
                "score": 0.80,
                "entry_price": 200.0,
                "rationale": "Negative news and weak trend.",
            }
        )
    return pd.DataFrame(rows)


def sample_opportunities() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "score": 0.84,
                "composite_news_score": 0.55,
                "ensemble_probability": 0.76,
                "evolved_score": 0.60,
                "atr_pct": 0.025,
                "volatility": 0.018,
                "news_analysis_mode": "LLM + lexical NLP",
                "llm_news_summary": "Material product catalyst.",
            },
            {
                "symbol": "TSLA",
                "score": 0.80,
                "composite_news_score": -0.50,
                "ensemble_probability": 0.27,
                "evolved_score": -0.50,
                "atr_pct": 0.050,
                "volatility": 0.040,
                "news_analysis_mode": "LLM + lexical NLP",
                "llm_news_summary": "Elevated event risk.",
            },
        ]
    )


def learning_trades() -> pd.DataFrame:
    rows = []
    for portfolio, returns in {
        "AI Growth Portfolio": [0.04, 0.03, 0.02, 0.05, 0.01, 0.04],
        "AI Defensive Portfolio": [-0.04, -0.03, -0.02, -0.05, 0.01, -0.04],
    }.items():
        for value in returns:
            rows.append(
                {
                    "portfolio": portfolio,
                    "status": "CLOSED",
                    "return_pct": value,
                    "news_regime": "POSITIVE",
                    "trend_regime": "BULLISH",
                    "volatility_regime": "LOW",
                }
            )
    return pd.DataFrame(rows)


def test_holdings_parser() -> None:
    assert parse_holdings("") == {}
    assert parse_holdings("AAPL:10, TSLA:-3\nMSFT=2") == {"AAPL": 10, "TSLA": -3, "MSFT": 2}
    try:
        parse_holdings("AAPL ten")
        raise AssertionError("Invalid holdings input should fail.")
    except ValueError:
        pass


def test_news_blend() -> None:
    opportunities = sample_opportunities().rename(columns={"composite_news_score": "news_score"})
    signals = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "llm_news_direction": 0.9,
                "llm_news_relevance": 0.9,
                "llm_news_novelty": 0.8,
                "llm_event_risk": 0.1,
                "llm_news_confidence": 0.9,
                "llm_news_horizon": "days",
                "llm_news_summary": "A specific material catalyst.",
            }
        ]
    )
    blended = merge_llm_news_signals(opportunities, signals)
    apple = blended.set_index("symbol").loc["AAPL"]
    assert apple["composite_news_score"] > apple["lexical_news_score"]
    assert apple["news_analysis_mode"] == "LLM + lexical NLP"


def test_learning_and_exact_orders() -> None:
    learned = learn_portfolio_weights(learning_trades()).set_index("portfolio")
    assert learned.loc["AI Growth Portfolio", "adaptive_weight"] > learned.loc["AI Defensive Portfolio", "adaptive_weight"]

    orders, allocations, evidence = build_client_trade_recommendations(
        plan=sample_plan(),
        opportunities=sample_opportunities(),
        portfolio_trades=learning_trades(),
        prices={"AAPL": 100.0, "TSLA": 200.0, "MSFT": 50.0},
        budget=20_000,
        holdings={"AAPL": 5, "MSFT": 2},
        risk_level="HIGH",
    )
    assert not orders.empty
    assert not allocations.empty
    assert not evidence.empty
    by_symbol = {symbol: frame for symbol, frame in orders.groupby("symbol")}
    assert by_symbol["AAPL"].iloc[0]["action"] == "BUY_TO_OPEN"
    assert int(by_symbol["AAPL"].iloc[0]["quantity"]) > 0
    assert by_symbol["TSLA"].iloc[0]["action"] == "SELL_SHORT"
    assert by_symbol["MSFT"].iloc[0]["action"] == "SELL_TO_CLOSE"
    apple = by_symbol["AAPL"].iloc[0]
    tesla = by_symbol["TSLA"].iloc[0]
    assert apple["stop_loss"] < apple["reference_price"] < apple["take_profit"]
    assert tesla["take_profit"] < tesla["reference_price"] < tesla["stop_loss"]
    assert 1.0 <= float(apple["recommended_leverage"]) <= 2.0
    assert int(apple["contextual_learning_samples"]) > 0


def test_no_qualified_candidate_closes_existing_holdings() -> None:
    weak_plan = pd.DataFrame(
        [
            {
                "portfolio": "AI Growth Portfolio",
                "symbol": "AAPL",
                "side": "LONG",
                "score": 0.10,
                "entry_price": 100.0,
                "rationale": "Weak and unconfirmed signal.",
            }
        ]
    )
    weak_opportunities = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "composite_news_score": 0.0,
                "ensemble_probability": 0.50,
                "evolved_score": 0.0,
                "atr_pct": 0.02,
                "volatility": 0.02,
            }
        ]
    )
    orders, allocations, _ = build_client_trade_recommendations(
        plan=weak_plan,
        opportunities=weak_opportunities,
        portfolio_trades=pd.DataFrame(),
        prices={"AAPL": 100.0, "TSLA": 200.0},
        budget=20_000,
        holdings={"AAPL": 5, "TSLA": -2},
        risk_level="LOW",
    )
    assert allocations.empty
    actions = orders.set_index("symbol")["action"].to_dict()
    assert actions == {"AAPL": "SELL_TO_CLOSE", "TSLA": "BUY_TO_COVER"}


def test_persisted_nan_features_fall_back_to_neutral_defaults() -> None:
    opportunities = sample_opportunities().copy()
    for column in ["composite_news_score", "ensemble_probability", "evolved_score", "atr_pct", "volatility"]:
        opportunities[column] = float("nan")
    orders, allocations, _ = build_client_trade_recommendations(
        plan=sample_plan(),
        opportunities=opportunities,
        portfolio_trades=pd.DataFrame(),
        prices={"AAPL": 100.0, "TSLA": 200.0},
        budget=20_000,
        holdings={},
        risk_level="HIGH",
    )
    assert not allocations.empty
    assert not orders.empty
    assert allocations["confidence"].notna().all()


def test_new_build_closes_previous_run() -> None:
    with TemporaryDirectory() as temp_dir:
        original = portfolio_manager.PORTFOLIO_FILE
        portfolio_manager.PORTFOLIO_FILE = Path(temp_dir) / "portfolio.csv"
        try:
            first_plan = pd.DataFrame(
                [
                    {
                        "portfolio": "AI Growth Portfolio",
                        "symbol": "AAPL",
                        "side": "LONG",
                        "agent": "Momentum Agent",
                        "quantity": 10,
                        "entry_price": 100.0,
                        "target_weight": 0.10,
                        "score": 0.80,
                        "rationale": "Initial run",
                        "news_score": 0.4,
                        "ensemble_probability": 0.7,
                        "evolved_score": 0.3,
                        "atr_pct": 0.02,
                        "volatility": 0.02,
                        "news_regime": "POSITIVE",
                        "trend_regime": "BULLISH",
                        "volatility_regime": "LOW",
                        "news_analysis_mode": "LLM + lexical NLP",
                    }
                ]
            )
            portfolio_manager.start_new_portfolio_run(first_plan, {"AAPL": 100.0})
            trades, _ = portfolio_manager.start_new_portfolio_run(first_plan, {"AAPL": 110.0})
            closed = trades[trades["status"].eq("CLOSED")]
            assert len(closed) == 1
            assert round(float(closed.iloc[0]["return_pct"]), 4) == 0.10
            assert closed.iloc[0]["news_regime"] == "POSITIVE"
        finally:
            portfolio_manager.PORTFOLIO_FILE = original


def main() -> None:
    test_holdings_parser()
    test_news_blend()
    test_learning_and_exact_orders()
    test_no_qualified_candidate_closes_existing_holdings()
    test_persisted_nan_features_fall_back_to_neutral_defaults()
    test_new_build_closes_previous_run()
    print("adaptive recommendation tests passed")


if __name__ == "__main__":
    main()
