from __future__ import annotations

import sys
from pathlib import Path

from connectors.config import configured, env, load_dotenv


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    load_dotenv()
    failures: list[str] = []
    warnings: list[str] = []
    provider = env("REALTIME_MARKET_PROVIDER", "schwab").lower()

    required_files = [
        "app.py",
        "requirements.txt",
        "Dockerfile",
        ".dockerignore",
        ".gitignore",
        ".env.example",
        "connectors/realtime_market.py",
        "engine/realtime_pnl.py",
    ]
    for relative in required_files:
        if not (ROOT / relative).exists():
            failures.append(f"Missing required deployment file: {relative}")

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").exists() else ""
    if ".env" not in {line.strip() for line in gitignore.splitlines()}:
        failures.append(".env is not explicitly ignored by Git.")
    if "data/" not in gitignore:
        failures.append("Runtime data/ is not ignored by Git.")

    if provider == "schwab":
        shared_credentials_ready = configured("SCHWAB_TRADING_ACCESS_TOKEN") or configured("SCHWAB_MARKET_DATA_ACCESS_TOKEN")
        if not shared_credentials_ready:
            warnings.append("No Schwab access token is configured for the shared quote feed.")
        if not (configured("SCHWAB_TRADING_REFRESH_TOKEN") or configured("SCHWAB_MARKET_DATA_REFRESH_TOKEN")):
            warnings.append("No Schwab refresh token is configured for automatic renewal.")
    else:
        shared_credentials_ready = configured("MASSIVE_API_KEY") or configured("POLYGON_API_KEY")
        if not shared_credentials_ready:
            warnings.append("No Massive/Polygon key is configured for the shared quote feed.")
    if env("ALLOW_LIVE_TRADING", "false").lower() == "true":
        warnings.append("ALLOW_LIVE_TRADING is enabled. Keep it false until production order routing is audited.")

    print("Deployment preflight")
    print(f"  Structural checks: {'PASS' if not failures else 'FAIL'}")
    print("  Live trading lock: " + ("LOCKED" if env("ALLOW_LIVE_TRADING", "false").lower() != "true" else "ENABLED"))
    print(f"  Real-time provider: {provider.upper()}")
    print("  Shared quote credentials: " + ("CONFIGURED" if shared_credentials_ready else "MISSING"))
    for warning in warnings:
        print(f"  WARNING: {warning}")
    for failure in failures:
        print(f"  ERROR: {failure}")
    print("  Note: credential presence does not prove token validity or streaming entitlement.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
