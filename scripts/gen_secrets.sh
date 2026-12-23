#!/usr/bin/env bash
# scripts/gen_secrets.sh
# Prints strong random secret values for .env to stdout.
# Writes nothing to disk or git.

set -euo pipefail

rand_hex() {
  local bytes="${1:-32}"
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex "${bytes}"
  else
    python3 -c "import secrets; print(secrets.token_hex(${bytes}))"
  fi
}

rand_pw() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -base64 24 | tr -d '\n/+='
  else
    python3 -c "import secrets; print(secrets.token_urlsafe(24).replace('-', '').replace('_', ''))"
  fi
}

cat <<EOF
# Paste into your server's .env file (generated locally; nothing written to disk).
JWT_SECRET=$(rand_hex 32)
INTERNAL_API_KEY=$(rand_hex 32)
POSTGRES_PASSWORD=$(rand_pw)
MONGO_PASSWORD=$(rand_pw)
REDIS_PASSWORD=$(rand_pw)
AIRFLOW_DB_PASSWORD=$(rand_pw)
AIRFLOW__API_AUTH__JWT_SECRET=$(rand_hex 32)
_AIRFLOW_WWW_USER_PASSWORD=$(rand_pw)
EOF

# Optionally emit a fresh VAPID P-256 key pair if py_vapid/cryptography is available.
PY_BIN=""
if [ -x ".venv/bin/python" ]; then
  PY_BIN=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
fi

if [ -n "${PY_BIN}" ] && "${PY_BIN}" -c "import py_vapid, cryptography" >/dev/null 2>&1; then
  "${PY_BIN}" - <<'PY'
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from py_vapid import Vapid
from py_vapid.utils import b64urlencode

v = Vapid()
v.generate_keys()
pub = b64urlencode(v.public_key.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint))
priv = b64urlencode(v.private_key.private_numbers().private_value.to_bytes(32, "big"))
print(f"VAPID_PUBLIC_KEY={pub}")
print(f"VAPID_PRIVATE_KEY={priv}")
PY
else
  echo "# Generate VAPID keys with: python main.py gen-vapid"
fi
