# News Corpus Audit (Step 2.4-S0)

- **Generated (IST)**: 2026-12-10T09:42:31+05:30
- **Tokenizer**: `BAAI/bge-base-en-v1.5`
- **Target chunk budget**: `512` tokens

## Overview & Coverage

- **Total articles**: 42
- **published_ist min**: `2016-10-05T10:00:07+05:30`
- **published_ist max**: `2026-11-08T15:05:11+05:30`
- **Date source breakdown**: `published_ist`=0, `published_at` (UTC->IST fallback)=42, missing=0
- **Share with empty `ticker[]`**: 0 / 42 (0.0%)
- **Share with empty `summary`**: 32 / 42 (76.2%)
- **Share with FinBERT sentiment scored**: 42 / 42 (100.0%)
- **Combined (headline + summary) > 512 tokens**: 0 / 42 (0.0%)

## Duplicate Headlines

- **Exact duplicate groups**: 11 (extra rows: 11)
- **Normalized (casefold/whitespace) duplicate groups**: 11 (extra rows: 11)

| Normalized headline | Count |
|---|---:|
| axis bank share price highlights: axis bank stock price history | 2 |
| coal india share price highlights: coal india ltd stock price history | 2 |
| hdfc bank share price highlights: hdfc bank stock price history | 2 |
| icici bank share price highlights: icici bank stock price history | 2 |
| itc share price highlights: itc stock price history | 2 |
| sbi life share price highlights: sbi life stock price history | 2 |
| sbi share price highlights: sbi stock price history | 2 |
| sun pharma share price highlights: sun pharma stock price history | 2 |
| tcs share price highlights: tcs stock price history | 2 |
| titan company share price highlights: titan company stock price history | 2 |
| wipro share price highlights: wipro stock price history | 2 |

## Articles Per Day — Last 90 Days (`2026-08-11` to `2026-11-08`)

- **Articles in 90-day window**: 21
- **Active days in 90-day window**: 1 / 90

| Date (IST) | Articles |
|---|---:|
| 2026-11-08 | 21 |

## Articles Per Ticker

### Top 15 Tickers

| Rank | Ticker | Articles |
|---:|---|---:|
| 1 | `SBIN` | 10 |
| 2 | `AXISBANK` | 3 |
| 3 | `HDFCBANK` | 3 |
| 4 | `ICICIBANK` | 3 |
| 5 | `ITC` | 3 |
| 6 | `SUNPHARMA` | 3 |
| 7 | `TATASTEEL` | 3 |
| 8 | `BAJFINANCE` | 2 |
| 9 | `COALINDIA` | 2 |
| 10 | `MARUTI` | 2 |
| 11 | `TCS` | 2 |
| 12 | `TITAN` | 2 |
| 13 | `WIPRO` | 2 |
| 14 | `ADANIPORTS` | 1 |
| 15 | `ASIANPAINT` | 1 |

### Bottom 15 Active Tickers (>0 articles)

| Rank | Ticker | Articles |
|---:|---|---:|
| 1 | `ADANIPORTS` | 1 |
| 2 | `ASIANPAINT` | 1 |
| 3 | `BHARTIARTL` | 1 |
| 4 | `HCLTECH` | 1 |
| 5 | `HINDUNILVR` | 1 |
| 6 | `INFY` | 1 |
| 7 | `KOTAKBANK` | 1 |
| 8 | `NESTLEIND` | 1 |
| 9 | `NTPC` | 1 |
| 10 | `RELIANCE` | 1 |
| 11 | `TATAMOTORS` | 1 |
| 12 | `BAJFINANCE` | 2 |
| 13 | `COALINDIA` | 2 |
| 14 | `MARUTI` | 2 |
| 15 | `TCS` | 2 |

### Bottom 15 NIFTY 50 Tickers (including zeros)

| Rank | Ticker | Articles |
|---:|---|---:|
| 1 | `ADANIENT` | 0 |
| 2 | `APOLLOHOSP` | 0 |
| 3 | `BAJAJ-AUTO` | 0 |
| 4 | `BAJAJFINSV` | 0 |
| 5 | `BPCL` | 0 |
| 6 | `BRITANNIA` | 0 |
| 7 | `CIPLA` | 0 |
| 8 | `DIVISLAB` | 0 |
| 9 | `DRREDDY` | 0 |
| 10 | `EICHERMOT` | 0 |
| 11 | `GRASIM` | 0 |
| 12 | `HDFCLIFE` | 0 |
| 13 | `HEROMOTOCO` | 0 |
| 14 | `HINDALCO` | 0 |
| 15 | `INDUSINDBK` | 0 |

### NIFTY 50 Tickers with Zero Articles (27 / 50)

`ADANIENT`, `APOLLOHOSP`, `BAJAJ-AUTO`, `BAJAJFINSV`, `BPCL`, `BRITANNIA`, `CIPLA`, `DIVISLAB`, `DRREDDY`, `EICHERMOT`, `GRASIM`, `HDFCLIFE`, `HEROMOTOCO`, `HINDALCO`, `INDUSINDBK`, `JSWSTEEL`, `LT`, `LTIM`, `M&M`, `ONGC`, `POWERGRID`, `SBILIFE`, `TATACONSUM`, `TECHM`, `TMPV`, `ULTRACEMCO`, `UPL`

### Non-NIFTY 50 Tickers Found in MongoDB (1)

`TATAMOTORS` (1)

## Text Length Percentiles (Characters & Embedding-Model Tokens)

| Field / Unit | Min | P25 | P50 | P75 | P90 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| headline (chars) | 51 | 59.5 | 65.0 | 71.0 | 95.7 | 97.9 | 108.9 | 113 |
| headline (tokens) | 11 | 11.0 | 13.0 | 16.5 | 21.0 | 26.7 | 31.2 | 32 |
| summary (chars) | 0 | 0.0 | 0.0 | 0.0 | 331.1 | 463.3 | 472.5 | 477 |
| summary (tokens) | 0 | 0.0 | 0.0 | 0.0 | 69.0 | 81.8 | 157.2 | 172 |
| headline+summary (chars) | 51 | 61.0 | 65.0 | 92.2 | 426.9 | 532.8 | 548.8 | 555 |
| headline+summary (tokens) | 11 | 11.0 | 13.0 | 26.8 | 91.8 | 99.0 | 173.4 | 191 |
