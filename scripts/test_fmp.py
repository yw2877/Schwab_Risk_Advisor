from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from connectors.config import load_dotenv
from connectors.fmp import fetch_earnings, fetch_intraday_chart, fetch_quote, fetch_stock_news


def check(name: str, fn):
    try:
        value = fn()
        print(f"{name}: ok")
        return value
    except Exception as exc:
        print(f"{name}: failed - {exc}")
        return None


def main() -> None:
    load_dotenv()
    symbol = "SCHW"
    quote = check("FMP quote", lambda: fetch_quote(symbol))
    chart = check("FMP hourly candles", lambda: fetch_intraday_chart(symbol, days=30, interval="hour"))
    news = check("FMP news", lambda: fetch_stock_news(symbol, limit=5))
    earnings = check("FMP earnings", lambda: fetch_earnings(symbol, limit=3))

    if quote:
        print("  quote:", quote.get("symbol"), quote.get("price"))
    if chart is not None:
        print("  hourly candles:", len(chart), chart["Date"].min(), "->", chart["Date"].max())
    if news is not None:
        print("  news:", len(news), news[0]["title"] if news else "no headlines")
    if earnings is not None:
        print("  earnings rows:", len(earnings))


if __name__ == "__main__":
    main()
