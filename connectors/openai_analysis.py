from __future__ import annotations

import json
import hashlib
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import pandas as pd

from connectors.config import env, load_dotenv


load_dotenv()


_AI_RESULT_CACHE: dict[str, tuple[float, str]] = {}
_AI_RESULT_CACHE_LOCK = threading.RLock()


def clear_ai_result_cache() -> None:
    with _AI_RESULT_CACHE_LOCK:
        _AI_RESULT_CACHE.clear()


def _local_market_read(index_frame: pd.DataFrame, notable_frame: pd.DataFrame, language: str = "en") -> str:
    if index_frame.empty:
        if language == "zh":
            return "暂时没有可用的市场指数数据。请连接行情数据源并刷新后，再运行 GPT 分析。"
        return "Market index data is not available yet. Connect market data providers and refresh before running GPT analysis."

    leaders = index_frame.sort_values("recent_return_pct", ascending=False).head(2)
    laggards = index_frame.sort_values("recent_return_pct").head(2)
    leader_text = ", ".join(f"{row.symbol} {row.recent_return_pct:.2f}%" for row in leaders.itertuples())
    laggard_text = ", ".join(f"{row.symbol} {row.recent_return_pct:.2f}%" for row in laggards.itertuples())
    alert_count = 0 if notable_frame.empty else int((notable_frame["alert_level"] != "Normal").sum())
    if language == "zh":
        return (
            "本地备用分析：当前市场整体多空混合。"
            f"相对领先：{leader_text}。相对落后：{laggard_text}。"
            f"监控范围内共有 {alert_count} 条需关注预警。配置 OPENAI_API_KEY 后可启用 GPT 叙述分析。"
        )
    return (
        "Local fallback analysis: current index tone is mixed. "
        f"Relative leaders: {leader_text}. Relative laggards: {laggard_text}. "
        f"Watchlist alert count: {alert_count}. Add OPENAI_API_KEY to enable GPT narrative analysis."
    )


def _call_openai_text(
    task_payload: dict[str, Any],
    system_prompt: str,
    max_output_tokens: int = 850,
    language: str = "en",
) -> str:
    api_key = env("OPENAI_API_KEY")
    if not api_key:
        if language == "zh":
            return "尚未配置 GPT。请添加 OPENAI_API_KEY 以启用高级文字分析。"
        return "GPT is not configured. Add OPENAI_API_KEY to enable premium narrative analysis."

    model = env("OPENAI_MODEL", "gpt-5.6-sol")
    cache_material = json.dumps(
        {"model": model, "system": system_prompt, "task": task_payload, "max_output_tokens": max_output_tokens},
        default=str,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    cache_key = hashlib.sha256(cache_material).hexdigest()
    cache_seconds = max(10.0, float(env("AI_RESULT_CACHE_SECONDS", "60") or 60))
    now = time.time()
    with _AI_RESULT_CACHE_LOCK:
        cached = _AI_RESULT_CACHE.get(cache_key)
        if cached and now - cached[0] < cache_seconds:
            return cached[1]
    payload: dict[str, Any] = {
        "model": model,
        "input": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(task_payload, default=str)},
        ],
        "max_output_tokens": max(16, int(max_output_tokens)),
    }
    request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=35) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        if language == "zh":
            return f"GPT 分析失败：HTTP {exc.code}。{detail[:320]}"
        return f"GPT analysis failed: HTTP {exc.code}. {detail[:320]}"
    except Exception as exc:
        if language == "zh":
            return f"GPT 分析失败：{exc}"
        return f"GPT analysis failed: {exc}"

    if data.get("output_text"):
        result = str(data["output_text"]).strip()
        with _AI_RESULT_CACHE_LOCK:
            _AI_RESULT_CACHE[cache_key] = (now, result)
        return result
    chunks: list[str] = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            if content.get("type") in {"output_text", "text"}:
                chunks.append(str(content.get("text", "")))
    empty_result = "GPT 未返回可读取的分析。" if language == "zh" else "GPT returned no readable analysis."
    result = "\n".join(part for part in chunks if part).strip() or empty_result
    if result != empty_result:
        with _AI_RESULT_CACHE_LOCK:
            _AI_RESULT_CACHE[cache_key] = (now, result)
    return result


def analyze_news_features_with_gpt(
    candidates: pd.DataFrame,
    max_candidates: int = 16,
) -> tuple[pd.DataFrame, str]:
    """Return structured, decision-safe news features for shortlisted symbols.

    The LLM classifies news; it does not choose quantities or place trades.
    Portfolio sizing remains deterministic and auditable in the recommendation
    engine. If GPT is unavailable, callers keep the lexical NLP score.
    """

    api_key = env("OPENAI_API_KEY")
    if not api_key:
        return pd.DataFrame(), "Lexical NLP fallback: OPENAI_API_KEY is not configured."
    if candidates.empty or "symbol" not in candidates.columns:
        return pd.DataFrame(), "Lexical NLP fallback: no shortlisted news candidates were available."
    columns = [column for column in ["symbol", "news_score", "news_headlines", "news_keywords"] if column in candidates.columns]
    records = candidates[columns].head(max(1, min(30, int(max_candidates)))).fillna("").to_dict(orient="records")
    if not records:
        return pd.DataFrame(), "Lexical NLP fallback: no shortlisted news candidates were available."

    model = env("OPENAI_NEWS_MODEL", env("OPENAI_MODEL", "gpt-5.6-sol"))
    schema = {
        "type": "object",
        "properties": {
            "signals": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "symbol": {"type": "string"},
                        "llm_news_direction": {"type": "number", "minimum": -1, "maximum": 1},
                        "llm_news_relevance": {"type": "number", "minimum": 0, "maximum": 1},
                        "llm_news_novelty": {"type": "number", "minimum": 0, "maximum": 1},
                        "llm_event_risk": {"type": "number", "minimum": 0, "maximum": 1},
                        "llm_news_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        "llm_news_horizon": {"type": "string", "enum": ["intraday", "days", "weeks", "structural", "unknown"]},
                        "llm_news_summary": {"type": "string"},
                    },
                    "required": [
                        "symbol",
                        "llm_news_direction",
                        "llm_news_relevance",
                        "llm_news_novelty",
                        "llm_event_risk",
                        "llm_news_confidence",
                        "llm_news_horizon",
                        "llm_news_summary",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["signals"],
        "additionalProperties": False,
    }
    task = {
        "candidates": records,
        "instructions": (
            "Classify only the supplied headlines. Direction is expected price impact from -1 bearish to +1 bullish. "
            "Relevance measures whether the headline is genuinely about the symbol. Novelty discounts repeated or generic headlines. "
            "Event risk measures gap/uncertainty risk, not direction. Be conservative when details are missing."
        ),
    }
    payload = {
        "model": model,
        "input": [
            {
                "role": "system",
                "content": (
                    "You are a financial-news classification component. Return structured features only. "
                    "Do not recommend trades, quantities, leverage, targets, or stops. Do not infer facts absent from the headlines."
                ),
            },
            {"role": "user", "content": json.dumps(task, default=str)},
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "news_intelligence",
                "strict": True,
                "schema": schema,
            }
        },
        "max_output_tokens": 1800,
        "store": False,
    }
    cache_material = json.dumps(payload, default=str, sort_keys=True, separators=(",", ":")).encode("utf-8")
    cache_key = "news-json-" + hashlib.sha256(cache_material).hexdigest()
    cache_seconds = max(10.0, float(env("AI_RESULT_CACHE_SECONDS", "60") or 60))
    now = time.time()
    with _AI_RESULT_CACHE_LOCK:
        cached = _AI_RESULT_CACHE.get(cache_key)
        if cached and now - cached[0] < cache_seconds:
            try:
                parsed = json.loads(cached[1])
                return pd.DataFrame(parsed.get("signals", [])), "LLM + lexical NLP (cached structured analysis)."
            except Exception:
                pass
    request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return pd.DataFrame(), f"Lexical NLP fallback: GPT news classification returned HTTP {exc.code}."
    except Exception as exc:
        return pd.DataFrame(), f"Lexical NLP fallback: GPT news classification was unavailable ({exc})."
    output_text = str(data.get("output_text", "") or "").strip()
    if not output_text:
        chunks = []
        for item in data.get("output", []):
            for content in item.get("content", []):
                if content.get("type") in {"output_text", "text"}:
                    chunks.append(str(content.get("text", "")))
        output_text = "".join(chunks).strip()
    try:
        parsed = json.loads(output_text)
        frame = pd.DataFrame(parsed.get("signals", []))
    except Exception:
        return pd.DataFrame(), "Lexical NLP fallback: GPT returned an unreadable structured-news response."
    if frame.empty:
        return pd.DataFrame(), "Lexical NLP fallback: GPT returned no usable news signals."
    with _AI_RESULT_CACHE_LOCK:
        _AI_RESULT_CACHE[cache_key] = (now, json.dumps(parsed, separators=(",", ":")))
    return frame, "LLM + lexical NLP structured news analysis is active."


def analyze_market_with_gpt(
    index_frame: pd.DataFrame,
    notable_frame: pd.DataFrame,
    news_frame: pd.DataFrame,
    language: str = "en",
) -> str:
    """Return a concise client-facing market analysis.

    The app remains usable without an OpenAI key; in that case it returns a deterministic local summary.
    """

    if not env("OPENAI_API_KEY"):
        return _local_market_read(index_frame, notable_frame, language)
    chinese = language == "zh"
    return _call_openai_text(
        {
            "index_data": index_frame.head(20).to_dict(orient="records"),
            "notable_watchlist_data": notable_frame.head(20).to_dict(orient="records"),
            "hot_news": news_frame.head(20).to_dict(orient="records"),
            "task": (
                "用简体中文总结当前市场基调、主要风险，以及 AI 模拟组合应偏好的交易类型。"
                if chinese
                else "Summarize current market tone, key risks, and what kind of trades AI portfolios should favor."
            ),
        },
        (
            "你是一名谨慎的高级市场分析师。请只用简体中文输出简洁、易懂的教育性分析。"
            "保留股票代码和 GPT、Schwab、MACD、RSI 等专有名词，不要声称结果确定，并说明交易想法需要用户确认。"
            if chinese
            else "You are a cautious premium market analyst. Produce concise educational analysis only. "
            "Do not claim certainty. Mention that trade ideas require user confirmation."
        ),
        max_output_tokens=750,
        language=language,
    )


def analyze_technical_with_gpt(symbol: str, indicator_frame: pd.DataFrame, score_frame: pd.DataFrame, latest_row: dict[str, Any]) -> str:
    return _call_openai_text(
        {
            "symbol": symbol,
            "indicator_snapshot": indicator_frame.head(30).to_dict(orient="records"),
            "bias_score": score_frame.head(20).to_dict(orient="records"),
            "latest_market_features": latest_row,
            "task": "Explain the technical setup in plain English for a user reviewing a paper-trading research app.",
        },
        (
            "You are a premium technical market analyst. Explain MACD, RSI, VWAP, ADX, Bollinger, trend, and risk in plain English. "
            "Be specific, cautious, and concise. Do not provide guaranteed outcomes or financial advice."
        ),
    )


def analyze_portfolio_with_gpt(plan_frame: pd.DataFrame, trades_frame: pd.DataFrame, opportunities_frame: pd.DataFrame) -> str:
    return _call_openai_text(
        {
            "portfolio_plan": plan_frame.head(80).to_dict(orient="records"),
            "current_paper_trades": trades_frame.head(120).to_dict(orient="records"),
            "opportunity_ranking": opportunities_frame.head(80).to_dict(orient="records"),
            "task": "Explain why the AI portfolios are allocated this way, what risks stand out, and what the user should monitor next.",
        },
        (
            "You are a premium AI portfolio analyst for a paper-trading research app. Explain allocations, long/short exposure, risk, and confidence. "
            "Make it understandable to a non-professional user. Clearly state this is simulation/research, not financial advice."
        ),
        max_output_tokens=950,
    )


def analyze_validation_with_gpt(kpi_frame: pd.DataFrame, agent_frame: pd.DataFrame, evolution_frame: pd.DataFrame, portfolio_frame: pd.DataFrame) -> str:
    return _call_openai_text(
        {
            "validation_kpis": kpi_frame.to_dict(orient="records"),
            "agent_validation": agent_frame.head(40).to_dict(orient="records"),
            "evolution_model_validation": evolution_frame.head(40).to_dict(orient="records"),
            "portfolio_validation": portfolio_frame.head(40).to_dict(orient="records"),
            "task": "Explain whether the AI system currently looks trustworthy based on paper-trading validation evidence.",
        },
        (
            "You are a cautious model validation analyst. Explain what evidence is strong, weak, missing, or too early. "
            "Avoid hype. Emphasize paper-trading limits and what data needs to accumulate before trust improves."
        ),
        max_output_tokens=900,
    )
