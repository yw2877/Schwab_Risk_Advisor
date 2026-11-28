# Schwab Risk Advisor

Python Shiny market-research and paper-trading application using Schwab market/account connectivity.

## What it includes

- Provider-first market data connectors for Schwab, Polygon, and a Stooq fallback.
- Multi-source news ingestion with explicit provider status.
- Watchlist news monitoring for multiple symbols, separate from the single-symbol analysis workspace.
- Self-evolving AI prediction models that read latest news, K-line structure, technical indicators, and model context.
- Baseline ML models: logistic regression, random forest, and gradient boosting, used as supporting signals.
- Provider status tab so missing API keys are visible instead of hidden.
- Alert tab for price, model-probability, volatility, RSI, moving-average, and news-sentiment triggers.
- Trade confirmation tab that creates order drafts, runs pre-trade checks, and requires human confirmation.
- AI paper trading tab with multiple independent strategy agents and live simulated P&L.
- Separate app windows for strategy replay, model confidence, data health, event risk, and portfolio risk.
- Watchlist Agents tab that scans multiple symbols and produces per-agent LONG/SHORT/FLAT style signals.
- AI Evolution tab that logs predictions, validates them against future K-lines, updates model weights, and marks weak models as watch/retired.
- Six AI portfolio strategies that rank the market and maintain distinct simulated long/short allocations.
- Customer-specific paper order guidance with exact share changes, leverage, stops, targets, budget, current holdings, and risk-preference controls.
- Schwab Link tab that prepares the account-connection workflow while keeping live access locked.

This is an educational research prototype, not financial advice.

## Run

```powershell
cd "C:\Users\16015\OneDrive\桌面\5381\schwab_risk_advisor"
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m shiny run --reload app.py
```

Then open the local URL printed by Shiny, usually `http://127.0.0.1:8000`.

## Data provider plan

### Market/K-line data

Priority order:

1. Schwab Trader API once OAuth tokens are available.
2. FMP historical chart if `ENABLE_FMP=true`, `FMP_API_KEY` is configured, and the FMP plan allows it.
3. Polygon aggregates if `POLYGON_API_KEY` is configured.
4. Yahoo Finance chart fallback for development only.
5. Stooq daily fallback for development only.

Minute/hour candles require Schwab, FMP, Polygon, or Yahoo. The Stooq fallback is daily only.

### News

Current low-cost development stage:

- Bloomberg
- TradingView
- CoinDesk
- Reuters
- CNBC
- MarketWatch
- Yahoo Finance
- Benzinga
- Seeking Alpha
- Investing.com

These are gathered through low-cost RSS/search routes where available. They are useful for development, but they are not a substitute for entitled real-time Bloomberg.

Target production stage:

- Bloomberg real-time through an entitled Bloomberg setup such as B-PIPE, SAPI, or BLPAPI.
- Paid news APIs such as Benzinga, Finnhub, Polygon, Alpha Vantage, FMP, MarketAux, Intrinio, or Tiingo.

FMP Stock News is available in code, but currently disabled by default with `ENABLE_FMP=false`.

Direct API news providers currently connected:

- Finnhub Company News.
- Benzinga News.
- Alpha Vantage News Sentiment.

To test them without printing API keys:

```powershell
python scripts\test_news_providers.py
```

Alpha Vantage free plans can rate-limit quickly, so provider calls are cached inside the app session.

The main `Ticker` input controls the single-symbol research workflow. The `Watchlist` input controls multi-symbol monitoring, so the app can scan names such as `SCHW, SPY, QQQ, AAPL, MSFT, NVDA, TSLA` without changing the main chart workspace.

## Required credentials

Create `.env` from `.env.example` and fill keys as they arrive.

Schwab:

- `SCHWAB_APP_KEY`
- `SCHWAB_APP_SECRET`
- `SCHWAB_REDIRECT_URI`
- `SCHWAB_ACCESS_TOKEN`
- `SCHWAB_REFRESH_TOKEN`
- `SCHWAB_ACCOUNT_HASH`

Trading safety:

- `ALLOW_LIVE_TRADING=false` by default
- `TRADE_WHITELIST=SCHW,SPY,QQQ`
- `MAX_DAILY_LOSS=300`
- `MAX_POSITION_PCT=10`

Bloomberg:

- `BLOOMBERG_API_MODE`
- `BLOOMBERG_HOST`
- `BLOOMBERG_PORT`

Bloomberg real-time news is mandatory for the final target system, but it requires Bloomberg entitlement and cannot be replaced by public web scraping.

## AI evolution engine

The self-evolving prediction engine is implemented in `engine/evolution.py`.

It currently maintains these independent models:

- News Pulse Model: latest news sentiment and event keywords.
- K-Line Trend Model: moving averages and trend structure.
- Momentum Breakout Model: recent returns, range breakouts, and volume confirmation.
- Risk Reversion Model: RSI, volatility, reversal, and no-trade risk.
- Hybrid Meta Model: combines news, K-line context, and baseline ensemble probability.

Each cycle:

1. Reads latest news and K-line features.
2. Resolves old pending predictions when enough future bars exist.
3. Runs a historical bootstrap to initialize model scores.
4. Generates new predictions for the current bar.
5. Updates model score, status, and weight.
6. Produces an evolved ensemble decision.

Files:

- `data/evolution_model_registry.csv`
- `data/evolution_predictions.csv`

Models begin as `active` or `watch`. A model is only eligible for `retired` after enough real resolved predictions exist, so news models are not unfairly killed by K-line-only bootstrap.

## Model roadmap

Current app has lightweight baseline ML models so the research loop runs quickly. These are support signals for the evolution engine, not the final intelligence layer.

Next upgrade:

- LightGBM/XGBoost/CatBoost for tabular technical features.
- FinBERT or another financial-language model for news/event sentiment.
- LSTM/Temporal CNN/PatchTST for sequence prediction.
- Walk-forward validation and dynamic model weighting by market regime.

## Trading workflow

The app is intentionally designed around human confirmation:

1. Models and alerts produce a signal.
2. The trade tab creates an order draft.
3. Pre-trade checks validate symbol, quantity, estimated order value, risk mode, and confidence.
4. You must select the confirmation checkbox.
5. Paper mode writes to `data/order_log.csv`.
6. Live mode requires Schwab OAuth, `SCHWAB_ACCOUNT_HASH`, and `ALLOW_LIVE_TRADING=true`.

Do not enable live trading until paper logs, order payloads, and Schwab account routing are verified.

## AI strategy agents

The simulated trading engine is implemented in `engine/ai_paper_trading.py`.

It currently runs independent AI strategy agents:

- Trend Agent: moving-average trend alignment.
- Mean Reversion Agent: RSI oversold/overbought logic.
- Breakout Agent: prior 20-bar high/low breakout with volume confirmation.
- Momentum Agent: recent and medium-term return strength.
- News Sentiment Agent: provider news sentiment and keywords.
- Event Risk Agent: event/news/volatility risk avoidance.
- Volatility Risk Agent: exposure control from realized volatility.
- Meta Ensemble Agent: aggregates other agents and model probability.

The paper engine can open and close simulated LONG and SHORT positions, mark them to market from the current price, and track realized/unrealized P&L in `data/ai_paper_trades.csv`. It does not send broker orders.

The Trust Score table is intentionally conservative at first. Agents remain in `learning` mode until they have enough closed simulated trades to judge performance.

Use `Run AI simulation step` for the active ticker, or `Run watchlist paper cycle` to let all watchlist symbols run through the agent framework.

## AI portfolio manager

The portfolio manager is implemented in `engine/ai_portfolio_manager.py`.

It is the top-level simulation layer:

1. Loads the live US-listed directory and bulk-screens every symbol through Schwab quotes.
2. Selects dynamic deep-analysis candidates from liquidity, price movement, unusual volume, pinned positions, and rotating exploration. The rotation keeps quiet and non-mainstream stocks in scope.
3. Pulls K-lines and multi-source news for those candidates, then runs technical indicators, ML models, strategy agents, and the evolution layer.
4. Persists the complete fast screen and deep-analysis cache independently, so Shiny remains responsive while coverage advances in a background process.
5. Ranks LONG/SHORT/FLAT opportunities and builds six distinct simulated portfolio strategies.
6. Applies capital, maximum-position, gross-exposure, leverage, borrow, and shorting constraints.
7. Applies the plan to a separate paper portfolio in `data/ai_portfolio_trades.csv`.

The fast screen covers every listed symbol in each completed snapshot. Expensive news/K-line/ML analysis is deliberately layered on dynamic candidates instead of retraining thousands of models inside a browser request. Open and user-added symbols are pinned, while a deterministic exploration cursor eventually rotates through the rest of the market.

This is the main credibility loop: AI must prove itself through simulated portfolio performance before any Schwab account connection or live order execution is considered.

## Adaptive customer recommendations

`engine/adaptive_recommendation.py` connects the news, model, portfolio, and customer layers:

1. Multi-source headlines receive lexical NLP features; shortlisted candidates can receive structured LLM direction, relevance, novelty, horizon, and event-risk features.
2. Those news features alter opportunity scores and the dedicated News-Driven portfolio before allocations are built.
3. The six AI portfolios vote on each symbol. Only completed paper trades update portfolio reliability weights.
4. Closed trades retain the news, trend, and volatility regime that existed when the position was opened. Similar-regime evidence adjusts future strategy weights conservatively.
5. The final paper plan combines portfolio consensus, adaptive strategy reliability, current news, technical/ML probability, and the evolution model.
6. The customer budget, current signed share quantities, and Low/Medium/High risk preference produce exact simulated buy, sell, short, or cover quantities plus leverage, stop-loss, and take-profit levels.

Current news is never copied backward across historical K-lines. Historical model training uses technical features, while the latest news feature is applied as a real-time decision overlay. This avoids evaluating today's headline against prices that occurred before the headline existed.

## Schwab link

The Schwab Link page is a locked preparation surface. It checks which OAuth and account fields are configured, but it does not ask for Schwab username/password and does not initiate live trading.

Final Schwab connection should use official OAuth:

1. User clicks a future Connect Schwab button.
2. Browser opens Schwab's official login and 2FA page.
3. Schwab redirects back with an authorization code.
4. The app exchanges that code for tokens.
5. Live orders remain blocked unless the user confirms and `ALLOW_LIVE_TRADING=true`.

## FMP integration

The FMP connector is implemented in `connectors/fmp.py`.

It tries these project-relevant endpoints:

- Quote: current price, change, and volume snapshot.
- Historical chart: 1 minute, 1 hour, or daily OHLCV candles.
- Stock news: company-specific headlines.
- Earnings: earnings and event-risk data.

To test the configured key without printing it:

```powershell
python scripts\test_fmp.py
```

If FMP returns `403 Forbidden` or `402 Payment Required`, the app will continue by falling back to Polygon/Yahoo where possible. Check the FMP dashboard for account verification, plan access, API usage limits, and whether the requested endpoints are included in your subscription.

Current project decision: keep FMP disabled unless we later decide to pay for a plan that includes quote, historical chart, stock news, and earnings endpoints.

## Real-time production architecture

`connectors/realtime_market.py` owns a process-wide market-data hub. Every Shiny session registers the symbols it currently needs, while the server maintains one union subscription upstream. Users do not open separate provider connections. Schwab is the primary real-time provider; Massive is disabled as a fallback unless explicitly enabled.

Data flow:

1. Schwab `LEVELONE_EQUITIES` WebSocket sends shared live equity quotes. The app obtains the socket configuration from Schwab `userPreference` after OAuth.
2. The hub stores only the latest in-memory snapshot for each subscribed symbol.
3. `engine/realtime_pnl.py` receives each fresh event, recalculates affected AI/manual paper books, and records the P&L point.
4. Shiny reads the shared snapshots and tracker history without making its own quote request.
5. If Schwab WebSocket is unavailable, one server-side Schwab `/quotes` REST fallback loop serves all users with exponential retry backoff. It is clearly labeled as fallback and never masquerades as a live stream.

Important rules:

- A quote older than the configured market-session threshold is `STALE`, not `LIVE`.
- Stale or disconnected quotes freeze simulated P&L.
- Pre-market and after-hours events are analysis-only; paper portfolios remain valued at the last regular-session mark.
- Completed historical candles are cached. The forming candle is merged from fresh live events.
- News defaults to a 30-second cache and GPT/AI narrative results default to 60 seconds, independently of live quote state.
- A live Schwab order re-reads the current Schwab quote, buying power, and positions immediately before submission. Stale or unverifiable broker state blocks the order.

Configuration:

```text
ENABLE_REALTIME_WEBSOCKET=true
REALTIME_MARKET_PROVIDER=schwab
SCHWAB_STREAM_PROFILE=trading
ENABLE_MASSIVE_FALLBACK=false
MASSIVE_WS_URL=wss://socket.massive.com/stocks
MASSIVE_REST_BASE=https://api.polygon.io
NEWS_CACHE_SECONDS=30
AI_RESULT_CACHE_SECONDS=60
LIVE_ORDER_MAX_QUOTE_AGE_SECONDS=5
LIVE_ORDER_MAX_PRICE_DEVIATION_PCT=0.02
```

Schwab streaming requires a current OAuth access/refresh token and streamer information returned by the authorized Schwab profile. Run the Schwab OAuth helper again when Schwab reports an invalid or revoked refresh token. The app remains honest and shows `STALE/OFFLINE` instead of inventing prices. Massive can be re-enabled only as an optional fallback by setting `ENABLE_MASSIVE_FALLBACK=true` and supplying a plan with the required entitlement.

Run deployment checks:

```powershell
python -m compileall -q app.py connectors engine scripts
python -m scripts.test_realtime_architecture
python -m scripts.test_simulation_engines
python -m shiny run --host 127.0.0.1 --port 8000 app.py
```

For internet deployment, inject secrets through the hosting platform's secret manager. Never upload `.env`, OAuth tokens, account hashes, runtime CSV files, or logs to GitHub.

GitHub Actions runs compilation, the real-time architecture tests, simulation-engine tests, and the deployment preflight on every push and pull request. Run the same preflight locally with:

```powershell
python -m scripts.deploy_preflight
```

The Docker image intentionally runs one Shiny server process, so every connected user shares one upstream market stream. If the service is later scaled to multiple containers, move the feed hub and latest snapshots to a dedicated ingestion service plus Redis/pub-sub so the deployment still has one logical upstream stream.

The `data/` directory is runtime state and is excluded from Git. Mount it persistently at `/app/data` before deploying. It contains the website account database, user paper positions and margin records, and the shared scanner cache.

The market pages allow guest access. Register or sign in with an email and password to use a personal paper account. Email delivery and password reset are not configured. Create the owner account on the server before opening public registration:

```sh
python -m scripts.create_site_admin owner@example.com
```

Run that command inside the same deployment and persistent data volume as the app. The administrator uses the existing local manual paper records and can access the Schwab and developer tabs. Regular accounts get separate paper records. Serve public deployments over HTTPS, set `AUTH_SECURE_COOKIE=true`, and forward the public host through the reverse proxy.

### Deploy on a VPS with Docker Compose

Install Docker Engine and its Compose plugin. Point a DNS A record for your website hostname to the VPS public IPv4 address and allow inbound TCP 80 and 443. The included Caddy config obtains and renews TLS certificates. Shiny's port 8000 stays on the Compose network. Keep that network limited to trusted services because Shiny trusts the forwarded client address from Caddy.

In a fresh checkout on the server, set `SITE_DOMAIN=market.example.com` in the project-root `.env`. Put provider credentials in `data/.env`, in a private host directory such as one created with `install -d -m 700 data`. Use `.env.example` as the template and restrict the file to mode 600. The container loads this file at `/app/data/.env`, so OAuth refresh writes survive redeployment. Compose enables secure login cookies and disables live order execution.

```sh
sudo docker compose config --quiet
sudo docker compose up -d --build app
sudo docker compose exec app python -m scripts.create_site_admin owner@example.com
sudo docker compose up -d caddy
sudo docker compose ps
```

Create the administrator once, before starting Caddy. Open the configured hostname over HTTPS and check guest access, sign-in, and the administrator tab. Set up market data credentials that are approved for your intended audience before enabling public live data. Keep backups of `data/` private because they contain credentials and user records.

For updates, run `git pull --ff-only` and `sudo docker compose up -d --build` in the same checkout. Preserve the host `data/` directory and the Caddy volumes. If you edit only the Caddyfile, reload it with `sudo docker compose exec caddy caddy reload --config /etc/caddy/Caddyfile --adapter caddyfile`.
