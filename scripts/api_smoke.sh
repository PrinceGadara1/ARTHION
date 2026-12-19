#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
PREFIX="/api/v1"
SMOKE_EMAIL="${SMOKE_EMAIL:-smoke@example.com}"
SMOKE_PASSWORD="${SMOKE_PASSWORD:-SmokePass123!}"

# Ensure smoke user exists (201 new, 409 already registered), then log in.
reg_code=$(curl -sS -o /dev/null -w "%{http_code}" -X POST "${BASE_URL}${PREFIX}/auth/register" \
    -H "Content-Type: application/json" \
    -d "{\"email\":\"${SMOKE_EMAIL}\",\"password\":\"${SMOKE_PASSWORD}\"}")
printf "%-4s %-58s -> %s (expect 201|409)\n" "POST" "${PREFIX}/auth/register" "$reg_code"
if [[ "$reg_code" != "201" && "$reg_code" != "409" ]]; then
    echo "ERROR: unexpected /auth/register status: ${reg_code}" >&2
    exit 1
fi

login_raw=$(curl -sS -X POST "${BASE_URL}${PREFIX}/auth/login" \
    -H "Content-Type: application/json" \
    -d "{\"email\":\"${SMOKE_EMAIL}\",\"password\":\"${SMOKE_PASSWORD}\"}" \
    -w "\n%{http_code}")
login_code=$(printf "%s" "$login_raw" | tail -n1)
login_resp=$(printf "%s" "$login_raw" | sed '$d')
printf "%-4s %-58s -> %s (expect 200)\n" "POST" "${PREFIX}/auth/login" "$login_code"
if [[ "$login_code" != "200" ]]; then
    echo "ERROR: /auth/login failed (${login_code}): ${login_resp}" >&2
    exit 1
fi
TOKEN=$(printf "%s" "$login_resp" | python3 -c "import sys,json; print(json.load(sys.stdin).get('access_token',''))" 2>/dev/null || echo "")

if [[ -z "$TOKEN" ]]; then
    echo "ERROR: failed to obtain access_token from /auth/login: ${login_resp}" >&2
    exit 1
fi
AUTH_HEADER="Authorization: Bearer ${TOKEN}"

hit() {
    local method="$1"
    local path="$2"
    local use_auth="${3:-no}"
    local expect="${4:-}"
    local code
    if [[ "$use_auth" == "auth" ]]; then
        code=$(curl -sS -o /dev/null -w "%{http_code}" -X "$method" "${BASE_URL}${path}" \
            -H "$AUTH_HEADER")
    else
        code=$(curl -sS -o /dev/null -w "%{http_code}" -X "$method" "${BASE_URL}${path}")
    fi
    if [[ -n "$expect" ]]; then
        printf "%-4s %-58s -> %s (expect %s)\n" "$method" "$path" "$code" "$expect"
        if [[ "$code" != "$expect" ]]; then
            echo "ERROR: ${method} ${path} returned ${code}, expected ${expect}" >&2
            exit 1
        fi
    else
        printf "%-4s %-58s -> %s\n" "$method" "$path" "$code"
    fi
}

hit GET  "${PREFIX}/health"
hit GET  "${PREFIX}/auth/me"                                   auth 200
hit GET  "${PREFIX}/stocks"
hit GET  "${PREFIX}/stocks/RELIANCE?days=30"
hit GET  "${PREFIX}/stocks/RELIANCE/ohlcv?days=30&interval=daily"
hit GET  "${PREFIX}/stocks/TCS/signal"                         no   401
hit GET  "${PREFIX}/stocks/TCS/signal"                         auth 200
hit GET  "${PREFIX}/stocks/TCS/news?limit=5"
hit GET  "${PREFIX}/nifty/prediction"
hit GET  "${PREFIX}/screener?min_signal=BUY&max_risk=medium&sector=IT"

gen_resp=$(curl -sS -X POST "${BASE_URL}${PREFIX}/analysis/generate" \
    -H "Content-Type: application/json" -H "$AUTH_HEADER" \
    -d '{"symbol":"INFY"}' -w "\n%{http_code}")
gen_code=$(printf "%s" "$gen_resp" | tail -n1)
gen_body=$(printf "%s" "$gen_resp" | sed '$d')
printf "%-4s %-58s -> %s\n" "POST" "${PREFIX}/analysis/generate" "$gen_code"

task_id=$(printf "%s" "$gen_body" | python3 -c "import sys,json; print(json.load(sys.stdin).get('task_id','missing'))" 2>/dev/null || echo "missing")
hit GET  "${PREFIX}/analysis/status/${task_id}"                auth
