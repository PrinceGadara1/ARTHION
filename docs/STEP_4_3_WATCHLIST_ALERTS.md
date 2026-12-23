# Step 4.3 — Watchlist, Price Alerts & Push Notifications (Website Scope)

Step 4.3 completes Phase 4 with synced cross-device watchlists (`/watchlist`, 308 redirect from `/portfolio`), one-shot price alerts (modal on `/stocks/[symbol]` + management section on `/watchlist`), and push-only Web Push notifications (`/settings` + `public/sw.js`).

> **Scope note:** Website only — PWA installability, web manifest, generated icon sets, install prompts, offline fallback pages, service-worker `fetch` interception, `caches.*` storage, update toasts, and background sync are intentionally deferred.

---

## 1. Watchlist Data Flow

```text
Browser (/watchlist or /stocks/[symbol])
  ├─ Initial SSR load ───────────► Server Component (`requireUser` on /watchlist)
  │                                  └─► `withAuthRetry` -> GET /api/v1/watchlist/quotes
  │                                        └─► PostgreSQL `watchlist_items` JOIN quotes/signals
  ├─ Toggle / remove star ───────► `useToggleWatchlist` (optimistic cache via `addToCache`/`removeFromCache`)
  │                                  └─► BFF `PUT|DELETE /api/watchlist/[symbol]` (Origin check + no-store)
  │                                        └─► FastAPI `/api/v1/watchlist/{symbol}` (max 50, idempotent)
  │                                        └─► On error: rollback snapshot + error toast; settle invalidates
  └─ Live quote overlay ─────────► `LivePriceProvider` -> WS `/ws/prices?ticket=<single-use>`
                                     └─► First 10 saved symbols only (`WS_MAX_SYMBOLS_PER_CLIENT = 10`)
```

- On `/watchlist`, `WatchlistPage` prefetches `/watchlist/quotes` and `/alerts` inside a **single** `withAuthRetry()` callback so concurrent calls never race on single-use refresh tokens (`GETDEL`).
- Legacy `/portfolio` and `/portfolio/:path*` routes return permanent `308` redirects to `/watchlist`.

---

## 2. Price Alert Lifecycle

```text
[Stock page "Set alert" modal]
        │  client checks 0.2x..5x last close + server enforces range (422) & tier limit (403: 3 free / 25 premium)
        ▼
    active ──(user Cancel: PATCH {status:"cancelled"})──► cancelled
      │  ▲                                                    │
      │  └───────(user Re-arm: PATCH {status:"active"})───────┘
      │
      │  (alert worker polls active alerts vs latest `price:{SYMBOL}`)
      ▼
  [atomic claim -> send push (retry max 3, drop 404/410 subs)]
      │
      ▼
  triggered (one-shot: stores `triggered_at` + `triggered_price`)
      │
      ├──(user Re-arm: PATCH {status:"active"})──► active (clears triggered fields)
      └──(user Delete: DELETE /api/alerts/{id})──► removed
```

- **UI creation**: `SetAlertButton` in `StockHero` opens an accessible portal dialog (`role="dialog"`, `aria-modal="true"`, keyboard focus trap, `Esc` dismiss, body scroll lock, focus restoration) and nudges users without push enabled to visit `/settings`. Guests link to `/login?next=/stocks/<SYMBOL>`.
- **UI management**: `AlertsSection` on `/watchlist` uses TanStack Query optimistic mutations (`useUpdateAlertStatus`, `useDeleteAlert`) with rollback and error toasts, displays status chips (`Active`, `Triggered` with price and `Asia/Kolkata` IST timestamp, `Cancelled`), and notes that alerts use delayed quotes and are not investment advice.
- **BFF routes**: `GET/POST /api/alerts` and `PATCH/DELETE /api/alerts/[id]` enforce `assertSameOrigin` on writes, `withAuthRetry`, `Cache-Control: private, no-store`, mapped `403`/`422`/`429` messages, and `Retry-After` forwarding on `429`.

---

## 3. Web Push Flow

1. **Key bootstrap**: `SettingsPage` (Server Component) reads `GET /api/v1/push/public-key` (`revalidate: 3600`) and passes only the public VAPID key to `NotificationsPanel`.
2. **Opt-in (user gesture only)**: clicking **Enable alerts** calls `Notification.requestPermission()` (never on page load). On `"granted"`, `subscribeToPush()` registers `/sw.js` (`scope: "/"`, `updateViaCache: "none"`), waits for `navigator.serviceWorker.ready`, calls `pushManager.subscribe({ userVisibleOnly: true, applicationServerKey })`, and `POST`s `{ endpoint, keys: { p256dh, auth } }` to `/api/push/subscribe` (rolling back the browser subscription if the server POST fails).
3. **Persistence & healing**: FastAPI upserts `push_subscriptions` by unique `endpoint` (max `5`/user), transferring ownership to the active user on conflict for shared-browser safety. Once per tab session after login, `PushSessionSync` (in `UserMenu` inside `RootLayout`, guarded by `sessionStorage["sx_push_sync_uid"]`) re-POSTs an existing `"granted"` subscription without registering a worker for guests or unsubscribed users.
4. **Delivery**: when an alert triggers (or the user triggers **Send test notification**, `3/hr`), the backend signs a JSON payload `{ title, body, tag, url }` using the VAPID private key and POSTs it to the browser's push service. Expired `404`/`410` endpoints are pruned automatically.
5. **Display & click**: the push service wakes `frontend/public/sw.js` (`push` event), which parses the payload with `try/catch` (fallback title `"ARTHION alert"`, mirroring `src/lib/push/payload.ts`) and calls `showNotification()`. On `notificationclick`, it validates `data.url` starts with `"/"` (and not `"//"` or `"/\\"`), closes the notification, and focuses/navigates an existing same-origin tab or opens a new window at `/stocks/<SYMBOL>`.
6. **Logout cleanup**: `LogoutButton` calls `unsubscribeFromPush()` with a 3 s timeout inside `try/catch` and clears the `sessionStorage` sync flag before calling `/api/auth/logout`, preventing the next user in the same browser from receiving the previous user's alerts.

---

## 4. Running the Four Processes

Start Docker backing stores first (`docker compose up -d postgres mongo redis`), ensure `.env` has `JWT_SECRET` (>= 32 chars) and VAPID keys (`python main.py gen-vapid`), and ensure migrations are applied (`alembic upgrade head`).

```bash
# 1. FastAPI API & WebSocket PriceHub (port 8000)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# 2. Live price publisher (add --always outside 09:15–15:30 IST trading hours)
python main.py stream-prices --interval 15 [--always]

# 3. Price alert evaluator & Web Push worker (add --always outside market hours)
python main.py check-alerts --interval 60 [--always]

# 4. Next.js frontend (port 3000)
cd frontend && npm run dev   # or: npm run build && npm run start
```

---

## 5. Known Limits

- **Delayed quotes**: `stream-prices` polls `yfinance` every `15 s` rather than consuming an exchange Level-1 feed, so triggers reflect delayed/indicative quotes and are not investment advice.
- **One-shot alerts**: each alert transitions `active → triggered` once; monitoring again requires manually clicking **Re-arm** (or creating a new alert).
- **No iPhone Safari push for normal websites**: iOS Safari does not deliver Web Push to regular browser tabs (only to Home Screen web apps on iOS 16.4+, which are out of scope without a manifest/install flow).
- **Process & market-hours dependency**: alerts only evaluate and fire while both `stream-prices` and `check-alerts` are running during NSE market hours (09:15–15:30 IST on trading days), unless `--always` is passed explicitly.
- **No offline/PWA support**: `public/sw.js` contains zero `fetch` listeners and zero `caches.*` usage (enforced by `src/lib/push/sw-guard.test.ts`).

---

## 6. Verification (S17)

- **PWA leftover check**: `frontend/public/` contains only `sw.js`; repo scan found zero manifest files, icon generators, install prompts, offline pages, update toasts, background sync hooks, `fetch` listeners, or `caches.*` calls outside the negative assertions in `src/lib/push/sw-guard.test.ts`.
- **Frontend security audit**: `cd frontend && npm audit --omit=dev` → **`0 vulnerabilities`**.
- **Backend test suite**: `pytest -q -m "not slow"` → **`561 passed, 1 deselected, 6 warnings in 45.34s`**.
- **Mobile Lighthouse (production `next start -H localhost -p 3000`, warmed sequentially)**:

| Route | Perf | A11y | BP | SEO | FCP | LCP | TBT | CLS | SI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `/` | `99` | `100` | `100` | `100` | `1.0 s` | `1.0 s` | `120 ms` | `0.006` | `1.2 s` |
| `/stocks/RELIANCE` | `94` | `100` | `100` | `100` | `1.1 s` | `1.1 s` | `290 ms` | `0` | `2.3 s` |
| `/screener` | `98` | `100` | `100` | `100` | `1.0 s` | `1.0 s` | `170 ms` | `0.002` | `1.5 s` |
| `/nifty` | `96` | `100` | `100` | `100` | `1.1 s` | `1.1 s` | `220 ms` | `0` | `2.8 s` |
| `/watchlist` | `100` | `100` | `100` | `63`* | `0.8 s` | `0.8 s` | `60 ms` | `0` | `0.9 s` |
| `/settings` | `100` | `100` | `100` | `63`* | `0.8 s` | `0.8 s` | `30 ms` | `0` | `0.9 s` |

*\*`/watchlist` and `/settings` intentionally score `63` on SEO because `frontend/src/app/robots.ts` disallows crawling authenticated user pages (`is-crawlable`).*
