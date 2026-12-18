#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
PREFIX="/api/v1"

hit() {
    local method="$1"
    local path="$2"
    local data="${3:-}"
    local code
    if [[ -n "$data" ]]; then
        code=$(curl -sS -o /dev/null -w "%{http_code}" -X "$method" "${BASE_URL}${path}" \
            -H "Content-Type: application/json" -d "$data")
    else
        code=$(curl -sS -o /dev/null -w "%{http_code}" -X "$method" "${BASE_URL}${path}")
    fi
    printf "%-4s %-58s -> %s\n" "$method" "$path" "$code"
}

hit GET  "${PREFIX}/health"
hit GET  "${PREFIX}/stocks"
hit GET  "${PREFIX}/stocks/RELIANCE?days=30"
hit GET  "${PREFIX}/stocks/RELIANCE/ohlcv?days=30&interval=daily"
hit GET  "${PREFIX}/stocks/TCS/signal"
hit GET  "${PREFIX}/stocks/TCS/news?limit=5"
hit GET  "${PREFIX}/nifty/prediction"
hit GET  "${PREFIX}/screener?min_signal=BUY&max_risk=medium&sector=IT"

gen_resp=$(curl -sS -X POST "${BASE_URL}${PREFIX}/analysis/generate" \
    -H "Content-Type: application/json" -d '{"symbol":"INFY"}' -w "\n%{http_code}")
gen_code=$(printf "%s" "$gen_resp" | tail -n1)
gen_body=$(printf "%s" "$gen_resp" | sed '$d')
printf "%-4s %-58s -> %s\n" "POST" "${PREFIX}/analysis/generate" "$gen_code"

task_id=$(printf "%s" "$gen_body" | python3 -c "import sys,json; print(json.load(sys.stdin).get('task_id','missing'))" 2>/dev/null || echo "missing")
hit GET  "${PREFIX}/analysis/status/${task_id}"
