from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from connectors.config import load_dotenv
from connectors.news_providers import (
    fetch_alpha_vantage_news,
    fetch_benzinga_news,
    fetch_finnhub_company_news,
)


def check(name: str, fn):
    try:
        rows = fn()
        print(f"{name}: ok ({len(rows)} items)")
        if rows:
            print("  first:", rows[0]["title"][:180])
    except Exception as exc:
        print(f"{name}: failed - {exc}")


def main() -> None:
    load_dotenv()
    symbol = "SCHW"
    check("Finnhub Company News", lambda: fetch_finnhub_company_news(symbol, 3))
    check("Benzinga News", lambda: fetch_benzinga_news(symbol, 3))
    check("Alpha Vantage News Sentiment", lambda: fetch_alpha_vantage_news(symbol, 3))


if __name__ == "__main__":
    main()
