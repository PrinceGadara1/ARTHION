# Step 4.2 — ARTHION Next.js Frontend (Stock Detail, Screener, NIFTY & Macro)

Step 4.2 completes the core analytical pages of the Next.js 16 (React 19, Turbopack, Ink & Saffron) frontend on top of the Step 4.1 auth/shell/Markets foundation and FastAPI B1–B6 endpoints.

## Pages & routes

| Route | Rendering | Primary data sources (server-side via `src/lib/api.ts`) | Highlights |
|---|---|---|---|
| `/` | Dynamic SSR (`revalidate`) | `GET /market/overview` + WS `/ws/prices` | Live NIFTY50/SENSEX `IndexCards` (ticket auth), market breadth, top gainers/losers, `SectorHeatmap`, `MoodSetter` |
| `/stocks/[symbol]` | Dynamic SSR + lazy islands | `GET /stocks/{symbol}`, `/news`, `/similar`, BFF `/api/stocks/[symbol]/signal`, `/api/analysis/{generate,status}` | `lightweight-charts` v5 candlesticks + SMA/MACD/RSI sub-panes (S7–S8), `SignalCard` + `ShapWaterfall` (S9), `AnalysisCard` + `NewsFeed` (S10), `FundamentalsCard` + `Week52Range` + `SimilarCompanies` (S11) |
| `/screener` | Dynamic SSR (`await searchParams`) | `GET /screener/universe` (`revalidate: 60`) | URL-serialised `ScreenerFilters` (`zod`), first-paint server filtering, `@tanstack/react-table` v9 + `@tanstack/react-virtual` (52 px fixed rows, overscan 8), mobile card list, dev-only `?stress=600` (S12) |
| `/nifty` | Dynamic SSR (`Promise.all`, `revalidate: 300`) | `GET /nifty/prediction`, `GET /nifty/macro` (B6), `GET /screener/universe` (B5) | `NiftyPredictionHero` (SVG semicircular `prob_up` gauge, ensemble spread track, defensive SHAP drivers, LLM outlook), lazy-loaded Recharts `MacroSection` (30d sparklines + FII/DII 10-session bar chart), responsive `NiftyTreemap` (`d3-hierarchy` squarified, `ResizeObserver`, mobile list + `sr-only` table) (S13) |

## Data flow

```text
Browser
  ├─ HTTP page load / RSC nav ──► Next.js Server Component (`src/lib/api.ts`, API_BASE_URL)
  │                                  └─► FastAPI `/api/v1/*` (PostgreSQL/TimescaleDB, MongoDB, Redis)
  ├─ Auth-gated actions ─────────► Next.js BFF Route Handlers (`/api/*`, httpOnly cookies + Origin check)
  │                                  └─► FastAPI (Bearer JWT, daily quota / premium enforcement)
  └─ Live index/price ticks ─────► WebSocket `${NEXT_PUBLIC_WS_URL}?ticket=<single-use>`
                                     └─► FastAPI `PriceHub` (Redis pub/sub `prices:*`)
```

- **Independent failure isolation (`/nifty`)**: all three fetches (`prediction`, `macro`, `universe`) run in parallel with `.catch(() => null)`, so a `500` or timeout on `/nifty/macro` renders `"Macro data unavailable"` while the prediction hero and treemap still display normally.
- **Lazy heavy visualisation islands**: `lightweight-charts` (on `/stocks/[symbol]`), `SignalCardClient`, and `MacroCharts` (`recharts` on `/nifty`) are loaded via `next/dynamic(..., { ssr: false })` with fixed-height skeletons (`CLS = 0`) so heavy chart libraries stay out of the initial SSR script payload.
- **Single-source-of-truth URL state (`/screener`)**: filters and sort live in query params (`parseFilters` drops malformed values, `serializeFilters` omits defaults), parsed on both the server (no unfiltered flash) and client (`router.replace(..., { scroll: false })`, 250 ms debounce for text/range inputs).
- **Backend macro cache (`B6`)**: `GET /api/v1/nifty/macro` serves `macro_daily` (last 30 valid sessions per series; missing series and null closes omitted, never defaulted to `0`) and `fii_dii_flows` (last 10 sessions + 5-session net sum in INR crore), cached in Redis (`nifty:macro`, TTL `NIFTY_MACRO_CACHE_TTL` = `300s`).

## Key caveats & known limitations

- **Daily-bar live updates**: `PriceChart` initializes with daily EOD OHLCV bars (`setData` strictly once) and updates the latest bar incrementally via `series.update()` (`applyTick`) from `/ws/prices`. Intraday 1m/5m candle history is not stored or charted.
- **Top-3 SHAP drivers**: Model explanations (`trading_signals.drivers` and `nifty_predictions.drivers`) expose only the top-3 drivers (plus a calendar-feature footnote when calendar share is high), not the full feature attribution vector. Drivers are defensively validated with `zod` and hidden if malformed.
- **Equal vs market-cap weighting**: `GET /market/overview` uses market-cap-weighted sector performance only when every counted constituent has `market_cap` in `fundamentals`; otherwise that sector falls back to equal weighting. Similarly, `NiftyTreemap` falls back to equal-area tiles if every row has null `market_cap`, and substitutes the positive median when only a subset is missing so remaining caps keep relative proportions without zero-area tiles.
- **Delayed / EOD quotes**: Quotes served via REST (`ohlcv`, `/screener/universe`, `/market/overview`) reflect daily EOD closes from TimescaleDB/yfinance, and `/ws/prices` polls yfinance every `STREAM_POLL_SECONDS` (15 s) during NSE market hours — ticks are delayed/indicative, not exchange-direct Level-1 feeds.
- **Ensemble spread ≠ statistical CI**: On `/nifty`, the `interval` (`[prob_up - prob_std, prob_up + prob_std]`, clipped to `[0, 1]`) measures raw cross-seed XGBoost disagreement (±1 std). It is **not** a calibrated frequentist confidence interval or return-magnitude prediction interval.
- **Macro sign conventions**: On `/nifty`, `INDIAVIX` and `BRENT` changes use the neutral/caution saffron (`accent`) token rather than green/red because rises in volatility or crude oil are generally headwinds for Indian equities.
- **Sentiment availability**: `/screener/universe` omits articles when absent (`sentiment_trend: null` if either 7-day window has zero scored articles); missing sentiment is never fabricated as `0`.

## Verification commands

```bash
# Backend macro endpoint tests
pytest tests/test_api_nifty.py -q

# Frontend checks & build
cd frontend && npm run gen:api && npm run typecheck && npm run lint && npm test && npm run build
```

See `CONTEXT.md` for per-route Lighthouse mobile scores and bundle measurements recorded at each milestone.
