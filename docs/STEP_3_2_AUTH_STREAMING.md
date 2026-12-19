# Step 3.2 — Auth, Tier Gating & Live Price Streaming

Step 3.2 adds bcrypt + JWT authentication (`HS256`), Redis-backed revocation and single-use refresh rotation, DB-backed tier gating (`free` vs `premium`), IST daily quota metering, and a Redis pub/sub + WebSocket live price feed (`PriceHub` + `python main.py stream-prices`).

---

## 1. Auth Flow

```text
1. Register
   Client ──POST /api/v1/auth/register {email, password}──► API
     • Normalize email (strip + lowercase); reject password > 72 UTF-8 bytes
     • Hash with bcrypt (BCRYPT_ROUNDS=12) -> INSERT INTO users (tier='free')
   Client ◄──201 {id, email, tier}  (or 409 if email exists)── API

2. Login
   Client ──POST /api/v1/auth/login {email, password}──► API
     • Look up user by lowercase email (dummy bcrypt check if missing to equalize timing)
     • Issue access JWT (15m, type="access", jti=uuid4)
     • Issue refresh JWT (7d, type="refresh", jti=uuid4)
     • Redis SET refresh:{jti} <user_id> EX 604800  (fails closed if Redis is down)
   Client ◄──200 {access_token, refresh_token, token_type:"bearer", expires_in:900}── API

3. Authenticated Call
   Client ──GET /api/v1/stocks/TCS/signal  Authorization: Bearer <access JWT>──► API
     • Verify HS256 signature, exp/iat, required claims, type=="access"
     • Redis EXISTS bl:{jti}  (fails closed if Redis is down -> 401 if revoked)
     • SELECT user from PostgreSQL `users` by sub (live tier, is_active=true)
     • Free tier: INCR quota:{user_id}:{YYYYMMDD} (IST), EXPIRE 48h on 1st hit
   Client ◄──200 payload  (or 401 / 403 / 429)── API

4. Rotate Refresh Token
   Client ──POST /api/v1/auth/refresh {refresh_token}──► API
     • Verify refresh JWT (type=="refresh") and active DB user
     • Atomic Redis GETDEL refresh:{old_jti}
       – Missing or mismatched sub => 401 "Refresh token revoked" (reuse rejected)
     • Issue new access JWT + new refresh JWT (SET refresh:{new_jti} <user_id> EX 604800)
   Client ◄──200 {access_token, refresh_token, token_type:"bearer", expires_in:900}── API

5. Logout
   Client ──POST /api/v1/auth/logout  Authorization: Bearer <access JWT>
            [optional body: {refresh_token}]──► API
     • Redis SET bl:{access_jti} "1" EX <remaining seconds until exp>
     • If refresh_token provided and valid with matching sub: Redis DEL refresh:{refresh_jti}
   Client ◄──204 No Content── API
```

---

## 2. Token Lifetimes & Redis Keys

All defaults live in `config/settings.py`.

| Token / Setting | Default | Notes |
|---|---|---|
| `JWT_ALGORITHM` | `HS256` | Pinned explicitly on `jwt.decode()`; `JWT_SECRET` required (min 32 chars) |
| `ACCESS_TOKEN_MINUTES` | `15` (`900s`) | Claims: `sub`, `tier`, `type="access"`, `jti`, `iat`, `exp` (DB tier always wins) |
| `REFRESH_TOKEN_DAYS` | `7` (`604800s`) | Claims: `sub`, `type="refresh"`, `jti`, `iat`, `exp`; single-use via `GETDEL` |
| `BCRYPT_ROUNDS` | `12` | Passwords `> 72` UTF-8 bytes rejected with `ValueError` (never truncated) |
| `FREE_DAILY_LIMIT` | `50` | Daily IST allowance on `GET /api/v1/stocks/{symbol}/signal` for `free` tier |

| Redis Key / Channel | Type | Value | TTL | Purpose |
|---|---|---|---|---|
| `refresh:{jti}` | String | `str(user_id)` | `7d` (`REFRESH_TOKEN_DAYS * 86400`) | Active single-use refresh tokens; consumed atomically with `GETDEL` |
| `bl:{jti}` | String | `"1"` | Remaining access `exp` seconds | Blacklist for logged-out access tokens (checked on every auth call) |
| `quota:{uid}:{YYYYMMDD}` | Counter | Integer count | `48h` (set when `count == 1`) | IST daily signal quota for `free` tier (`premium` bypasses) |
| `rl:{ip}:{window}` | Counter | Integer count | `60s` (`window = int(now // 60)`) | Per-IP rate limit (`100/min`); fails open if Redis is down; `/health` exempt |
| `rl_analysis:user:{id}:{window}` | Counter | Integer count | `3600s` (`window = int(now // 3600)`) | Per-user on-demand LLM cap (`5/hr`) on `POST /analysis/generate` |
| `wsticket:{ticket}` | String | `str(user_id)` | `30s` (`WS_TICKET_TTL_SECONDS`) | Single-use browser WebSocket auth ticket; consumed atomically via `GETDEL` |
| `price:{SYMBOL}` | String | Float string | `60s` (`PRICE_TTL_SECONDS`) | Latest cached price snapshot (also read on WS subscribe) |
| `prices:{SYMBOL}` | Pub/Sub | JSON tick | n/a | Live price broadcast channel (plural) |

> `JWT_SECRET` startup check: FastAPI lifespan calls `settings.require_jwt_secret()` before accepting requests or starting `PriceHub`. Because `config/settings.py` loads `.env` with `override=False`, use `JWT_SECRET="" uvicorn src.api.main:app` (or remove `JWT_SECRET` from `.env`) to verify the refusal locally.

---

## 3. Endpoint Gating Table

REST routes are mounted under `{API_PREFIX}` (`/api/v1`); the WebSocket route is mounted at root.

| Method & Path | Auth / Dependency | Tier & Quota / Limit |
|---|---|---|
| `GET /api/v1/health` | Public | Exempt from IP rate limiter |
| `POST /api/v1/auth/register` | Public | 100/min per IP |
| `POST /api/v1/auth/login` | Public | 100/min per IP |
| `POST /api/v1/auth/refresh` | Valid `refresh_token` body | 100/min per IP; single-use `GETDEL` |
| `POST /api/v1/auth/logout` | `require_user` | 100/min per IP; revokes access `jti` (+ optional refresh) |
| `GET /api/v1/auth/me` | `require_user` | 100/min per IP |
| `POST /api/v1/auth/ws-ticket` | `require_user` | 100/min per IP; single-use ticket (`30s` TTL) |
| `GET /api/v1/stocks` | Public | 100/min per IP |
| `GET /api/v1/stocks/{symbol}` | Public | 100/min per IP |
| `GET /api/v1/stocks/{symbol}/ohlcv` | Public | 100/min per IP |
| `GET /api/v1/stocks/{symbol}/news` | Public | 100/min per IP |
| `GET /api/v1/nifty/prediction` | Public | 100/min per IP |
| `GET /api/v1/screener` | `get_optional_user` | Public (100/min per IP); `min_confidence` requires `premium` (`403` otherwise) |
| `GET /api/v1/stocks/{symbol}/signal` | `require_user_metered` | `free`: `50`/day IST (`429` + `X-RateLimit-Daily-*` & `Retry-After`); `premium`: unlimited |
| `POST /api/v1/analysis/generate` | `require_premium` | `401` anon / `403` free; `5`/hr cap keyed by `user:{id}` |
| `GET /api/v1/analysis/status/{task_id}` | `require_premium` | `401` anon / `403` free; 100/min per IP |
| `WS /ws/prices?ticket=<t>` or `?token=<access>` `[&symbols=A,B]` | Origin check + pre-accept ticket (`GETDEL`) or access JWT | Disallowed `Origin` or bad/used/expired ticket/token -> close `1008`; max `200` conns (`1013`), `10` symbols/client |

---

## 4. Pub/Sub Channel Contract

`src/streaming/publisher.py` runs outside FastAPI (`python main.py stream-prices`):

- **Polling**: fetches all `NIFTY_50_TICKERS` via `YFinanceSource` and benchmark indices (`INDEX_TICKERS`: `NIFTY50` → `^NSEI`, `SENSEX` → `^BSESN`) via `YFinanceIndexSource` every `STREAM_POLL_SECONDS` (`15s`). Skips all fetches outside `09:15–15:30 IST` on NSE trading days unless `--always` is passed. A failing index source never raises or blocks stock publishing (and vice versa).
- **Validation**: drops non-dict, non-finite, or `<= 0` prices; strips `.NS` suffix and uppercases symbols.
- **Atomic write per cycle** (one non-transactional Redis pipeline):
  - `PUBLISH prices:{SYMBOL}` (plural) with JSON payload:
    ```json
    {"symbol": "RELIANCE", "price": 1234.5, "ts": "2026-12-19T06:00:00+00:00"}
    ```
  - `SET price:{SYMBOL} "<price>" EX 60` (singular cache key, `PRICE_TTL_SECONDS=60`).
- **Fan-out**: `PriceHub` (`src/streaming/hub.py`) runs one shared async `psubscribe prices:*` listener inside FastAPI's lifespan with reconnect backoff `1.0s -> 30.0s`.

---

## 5. WebSocket Message Contract

Endpoint: `ws://<host>:8000/ws/prices?ticket=<t>[&symbols=RELIANCE,TCS]` (browser flow) or `?token=<access JWT>` (non-browser/loadtest flow).

- **WebSocket auth & Origin check (before `accept()`)**:
  - **Origin header**: if `Origin` is present and not listed in `WS_ALLOWED_ORIGINS` (defaults to `API_CORS_ORIGINS`), close with `1008` before consuming any ticket. Missing `Origin` (non-browser clients such as Locust/Python) is allowed.
  - **Ticket flow (browser)**: call `POST /api/v1/auth/ws-ticket` (authenticated) → returns `{"ticket": "<token_urlsafe(32)>", "expires_in": 30}` stored at Redis `wsticket:{ticket}` = `user_id` (TTL `WS_TICKET_TTL_SECONDS=30`). On connect, `stream.py` consumes it atomically via `GETDEL` and verifies the user is still active in PostgreSQL.
  - **Token flow (CLI/loadtest)**: `?token=<access JWT>` remains supported and runs the same signature/expiry/blacklist/active-user checks.
- **Handshake close codes**:
  - `1008` (Policy Violation): disallowed `Origin`, missing/invalid/expired/reused ticket, invalid/expired/revoked/wrong-type token, or inactive user.
  - `1013` (Try Again Later): `WS_MAX_CONNECTIONS` (`200`) reached.
  - `1001` (Going Away): idle timeout (`WS_PONG_TIMEOUT_SECONDS = 60s` with no inbound message).
- **Client → Server messages** (JSON objects; symbols accept `VALID_SYMBOLS | INDEX_TICKERS` keys (`NIFTY50`, `SENSEX`), while REST `/stocks/{symbol}` remains `VALID_SYMBOLS`-only; invalid JSON/actions/symbols return `{"error": ...}` and keep the socket open):
  ```json
  {"action": "subscribe", "symbols": ["RELIANCE", "TCS"]}
  {"action": "unsubscribe", "symbols": ["TCS"]}
  {"type": "pong"}
  {"type": "ping"}
  ```
- **Server → Client messages**:
  - Subscription ack: `{"type": "subscribed", "symbols": ["RELIANCE", "TCS"]}` / `{"type": "unsubscribed", "symbols": ["RELIANCE"]}`
  - Initial cached snapshot (on subscribe, when `price:{SYMBOL}` exists):
    `{"symbol": "RELIANCE", "price": 1234.5, "ts": null, "cached": true}`
  - Live tick (forwarded verbatim from Redis `prices:{SYMBOL}`):
    `{"symbol": "RELIANCE", "price": 1234.5, "ts": "2026-12-19T06:00:00+00:00"}`
  - Heartbeat: `{"type": "ping"}` every `WS_PING_INTERVAL_SECONDS` (`30s`); replies `{"type": "pong"}` to client `ping`.
  - Error: `{"error": "<message>"}` (e.g., invalid symbol or exceeding `WS_MAX_SYMBOLS_PER_CLIENT = 10`).

---

## 6. Running the 3 Processes

Run from the repository root with `.env` configured (including `JWT_SECRET` >= 32 chars) and migrations applied (`alembic upgrade head`):

```bash
# 1. Backing stores (Redis on localhost:6379, TimescaleDB on 5433, Mongo on 27018)
docker compose up -d redis postgres mongodb   # or full stack: docker compose up -d

# 2. FastAPI server (starts PriceHub psubscribe listener in lifespan)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# 3. Live price publisher (separate terminal; --always ignores 09:15–15:30 IST guard)
python main.py stream-prices [--once] [--interval 15] [--always]
```

Verify everything end-to-end:

```bash
bash scripts/api_smoke.sh
```

---

## 7. Upgrading a User to Premium

```bash
# Upgrade an existing registered user to premium (or revert with --tier free)
python main.py set-tier --email user@example.com --tier premium
```

Because `get_optional_user()` and `require_user()` always read `tier` from PostgreSQL `users` rather than trusting the JWT `tier` claim alone, the upgrade takes effect immediately on the user's next request without requiring re-login.

---

## 8. Known Limits

1. **HS256 single secret**: Every token issuer and verifier shares one symmetric `JWT_SECRET` (no asymmetric RS256/EdDSA separation, no `kid`-based key rotation). Rotating `JWT_SECRET` immediately invalidates all active access and refresh tokens.
2. **Subscriptions lost on server restart**: `PriceHub` keeps `{symbol: set[WebSocket]}` strictly in process memory. Restarting FastAPI drops all connections and subscriptions; clients must reconnect and re-subscribe.
3. **`yfinance` is polled, not tick-by-tick**: `YFinanceSource` batches Yahoo Finance 1-minute bars every `STREAM_POLL_SECONDS` (`15s`) with a `fast_info` fallback outside market hours. Quotes can be delayed, incomplete, or rate-limited compared to an exchange WebSocket feed.
4. **In-process background analysis tasks & single-instance state**: On-demand LLM jobs run in FastAPI `BackgroundTasks` rather than a durable queue, and Redis rate limiting fails open if Redis goes down (auth revocation checks fail closed).

---

## 9. Load Test Results (S7)

Harness: `loadtest/locustfile.py` (`requirements-loadtest.txt`: `locust`, `websocket-client`).
Each virtual user authenticates once from a bounded pool (`LOADTEST_USER_POOL_SIZE`, default `200`), opens `/ws/prices?token=...`, subscribes to 3 random NIFTY 50 symbols, replies to server `ping` frames with `pong`, records `ws:tick_latency` (`receive_utc - tick.ts` in ms; excludes initial `cached: true` snapshots), and hits `GET /api/v1/stocks` at low weight (`wait_time = between(10, 20)`).

> Note: From localhost (`127.0.0.1`), 100 concurrent users exceed the default `API_RATE_LIMIT_PER_MIN=100` during login and `GET /api/v1/stocks` polling. Override `API_RATE_LIMIT_PER_MIN` (e.g. `10000`) for load testing, or expect `429` responses. During NSE market hours, `tick.ts` is the 1-minute bar timestamp, so `ws:tick_latency` reflects bar age + delivery latency.

| Run | Users / Spawn / Duration | `ws:tick_latency` p50 (ms) | `ws:tick_latency` p95 (ms) | Failures / Rejections | Notes |
|---|---|---:|---:|---|---|
| Baseline (`WS_MAX_CONNECTIONS=200`) | `100u / 10/s / 2m` | `75,387,000` (~20.9h bar age)* | `75,422,000` (~20.9h bar age)* | `0 / 2,245` (`0.00%`, exit `0`) | `ws:connect` 100/100 (p50 `22ms`, p95 `31ms`, max `195ms`); `GET /stocks` 550/550 (p50 `340ms`, p95 `460ms`); `login` p50 `410ms`, `register` p50 `430ms` (bcrypt=12); `1,395` ticks delivered; last 20 API log lines: clean `INFO: connection closed` |
| Cap check (`WS_MAX_CONNECTIONS=50`) | `100u / 10/s / 1m` | _TBD_ | _TBD_ | _TBD_ | Expect ~50 `ws:rejected_http_403` / `ws:rejected_1013` closes, no crash |
| Server restart mid-test | `100u / 10/s / 2m` | _TBD_ | _TBD_ | _TBD_ | Clients disconnect cleanly and reconnect |

*\*Baseline ran on Saturday `2026-12-19 12:24–12:26 IST`, so `yfinance` emitted Friday's last `1m` bar timestamp (`ts`). Across all `1,395` ticks, `min = 75,316,558 ms` and `max = 75,422,029 ms` (a `105s` span matching the test window, confirming timely delivery after the `OPCODE_PING -> pong` fix).*
*Diagnostic first attempt (before freeing port `8000` and adding `OPCODE_PING` pong handling) hit `Errno 98` on uvicorn startup, causing `429`s from the old `100/min` server and `83` `ws:closed_1011` keepalive timeouts.*

