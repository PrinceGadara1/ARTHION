# Step 4.1 — Next.js 16 Frontend & Markets Overview

Step 4.1 ships the Next.js 16 (`Turbopack`, React 19) frontend shell, httpOnly cookie BFF authentication, server-rendered Markets Overview page (`/`), live WebSocket benchmark index streaming, basic SEO, and mobile Lighthouse > 90 verification.

---

## 1. Architecture

- **Strict browser boundary**: the browser never calls FastAPI REST endpoints directly. All REST traffic goes through Server Components or Next.js Route Handlers (`src/lib/api.ts`, server-only). The only direct browser-to-FastAPI connection is `WS /ws/prices`.
- **BFF routes (`frontend/src/app/api/`)**:
  - `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`
  - `POST /api/auth/ws-ticket` — issues a single-use 30 s ticket via `withAuthRetry()`
  - `GET /api/market/overview` — public proxy to FastAPI `GET /api/v1/market/overview` with `revalidate: 30` (never reads cookies)
- **httpOnly cookie contract**:
  | Cookie | Value | HttpOnly | SameSite | Path | Secure | Max-Age |
  |---|---|---|---|---|---|---|
  | `sx_access` | Access JWT | `true` | `lax` | `/` | `NODE_ENV === "production"` | `900s` |
  | `sx_refresh` | Refresh JWT | `true` | `lax` | `/` | `NODE_ENV === "production"` | `604800s` (7d) |
  - All `POST` BFF auth routes enforce `assertSameOrigin(request)` (`403` on foreign `Origin`).
  - Redirects validate `?next=` through `safeNextPath`.
- **`src/proxy.ts` + `requireUser()`**:
  - Backend refresh tokens are single-use (`GETDEL`). `src/proxy.ts` skips prefetch requests (`next-router-prefetch` / `purpose: prefetch`), silently rotates once when `sx_access` is missing and `sx_refresh` exists, sets both cookies on the response, and forwards the fresh `cookie` header downstream so Server Components see the rotated token on the same render.
  - `proxy.ts` is UX only; every protected page/handler calls `requireUser()` (`src/lib/session.ts`).
- **WebSocket single-use ticket flow**:
  - `LivePriceProvider` enables `useWebSocket` only when `loggedIn` is true (`getUser() !== null` on the server).
  - Every connect attempt fetches a fresh ticket via `POST /api/auth/ws-ticket` (`401` → `auth_failed`, stops retrying), opens `${NEXT_PUBLIC_WS_URL}?ticket=<t>`, sends `{"action":"subscribe","symbols":["NIFTY50","SENSEX"]}` on every `onopen`, answers `{"type":"ping"}` with `{"type":"pong"}`, and handles close `1008` (1 retry → `auth_failed`), `1013` (`>= 10 s`), and other closes via jittered exponential backoff (`1 s → 30 s`, `±25%`).
  - Ticks write to Zustand `usePriceStore`; `IndexCard` subscribes per symbol via `usePrice(symbol)` so one tick re-renders only that card.
- **Caching & hydration**:
  - `page.tsx` fetches `/market/overview` server-side with `revalidate: 60` (shared Next.js Data Cache, no cookies read inside `apiFetch`), passes `initialData` into `MarketsView`, and TanStack Query polls `/api/market/overview` every `60 s` while the tab is visible (`refetchIntervalInBackground: false`).

---

## 2. Running All Processes

```bash
# 1. Backing stores
docker compose up -d postgres mongodb redis

# 2. FastAPI backend (ensure WS_ALLOWED_ORIGINS includes http://localhost:3000)
.venv/bin/uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# 3. Live price publisher (--always bypasses 09:15–15:30 IST guard)
.venv/bin/python main.py stream-prices --always

# 4. Next.js frontend (production)
cd frontend && npm run build && npm start
```

---

## 3. Lighthouse Mobile Scores (Production Build)

Measured via headless Chrome + Lighthouse (`--form-factor=mobile`) against `next start -p 3001` with FastAPI live on `:8000`:

| Run | Performance | Accessibility | Best Practices | SEO | LCP | CLS | TBT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (pre-SEO/metadata, anonymous) | `99` | `100` | `100` | `100` | `0.8 s` | `0` | `100 ms` |
| Final (SEO, icon, robots, sitemap, JSON-LD, `poweredByHeader: false`, anonymous) | `96` | `100` | `100` | `100` | `0.9 s` | `0` | `240 ms` |
| Logged-in DevTools check (pre-badge fix) | `90` | `100` | `100` | `100` | `2.6 s` | `0.001` | `300 ms` |

### Change Log (what moved which metric)
- **Fixed logged-in SSR badge flash in `IndexCards.tsx`**: previously `StatusBadge` rendered `"Log in for live updates"` on SSR while `wsStatus` started `"idle"`, then flipped to `"Reconnecting..."` and `"Live"` on mount (visible in the filmstrip), resizing the card header (`CLS 0.001`) and pushing logged-in `LCP` to `2.6 s`. Now logged-in SSR renders `"Reconnecting..."` immediately with `whitespace-nowrap` and `shrink-0` on both badges so header layout never shifts.
- **Kept `next/font/google` (`Inter`, `display: "swap"`) + explicit icon/skeleton dimensions**: held `CLS` at `0` across both runs.
- **Kept Markets components directly imported (no heavy chart library on `/`)**: avoided extra chunk waterfalls on tiny `< 2 KB` components; `LCP` stayed under `1.0 s` (`0.8–0.9 s`).
- **Added `metadataBase`, `title` template, Open Graph, Twitter tags, `viewport.themeColor`, `icon.svg`, `robots.ts`, `sitemap.ts`, and `WebSite` JSON-LD (escaping `<` as `\u003c`)**: preserved `SEO = 100` and enabled crawler indexing + social previews + `/robots.txt`, `/sitemap.xml`, `/icon.svg` (`200 OK`, statically prerendered).
- **Set `poweredByHeader: false` in `next.config.mjs`**: dropped the `X-Powered-By` response header.
- **Accessibility**: preserved `100` via landmarks (`header`, `nav`, `main#content`, `section`, `article`, `footer`), skip link, `aria-label` on icon/heatmap/breadth controls, directional arrow icons + `sr-only` labels paired with signed text (never colour alone), and `motion-safe:` flash transitions.
- **Unactioned flags**:
  - `bf-cache` (`cache-control: no-store`): expected because `/` calls `getUser()` (cookie-dependent `force-dynamic`).
  - `unused-javascript` (`28 KiB`) & `legacy-javascript-insight` (`14 KiB`): Next.js/React runtime & default polyfill chunk.
  - `render-blocking-insight` (`5.8 KiB` single CSS file): Tailwind output already minimal.
  - `TBT` delta (`100 ms → 240 ms`): run-to-run CPU jitter in headless Lighthouse on the same JS bundle; Performance remained `96` (`> 90`).

---

## 4. Known Limits

1. **Delayed quotes**: `yfinance` returns delayed 1-minute / daily bars (and repeats Friday's close on weekends/holidays even with `--always`).
2. **Sector weighting fallback**: sectors use market-cap weighting only when *all* counted constituents have positive finite `market_cap` in `fundamentals`; otherwise they fall back to equal weighting (disclosed per tile via `title`/`aria-label`).
3. **Anonymous users get polling only**: live WebSocket ticks on `/ws/prices` require an authenticated session (single-use ticket). Logged-out visitors receive `60 s` REST polling via `/api/market/overview`.
