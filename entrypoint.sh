#!/usr/bin/env bash
# Container entrypoint: reconstruct secrets from env vars (Fly secrets), then
# run the supervisor which keeps all services alive.
set -e
export DASH_HOST=0.0.0.0   # dashboards must bind all interfaces in container

# The RSA private key is passed as a base64-encoded Fly secret so it never
# lives in the image or git. Decode it to the path config expects.
if [ -n "$KALSHI_PRIVATE_KEY_B64" ]; then
  echo "$KALSHI_PRIVATE_KEY_B64" | base64 -d > secrets/kalshi_private_key.pem
  chmod 600 secrets/kalshi_private_key.pem
  echo "[entrypoint] private key restored from env"
fi

# .env for config.py (KALSHI_API_KEY_ID comes from a plain Fly env var)
{
  echo "KALSHI_API_KEY_ID=${KALSHI_API_KEY_ID}"
  echo "KALSHI_PRIVATE_KEY_PATH=secrets/kalshi_private_key.pem"
} > .env

# LIVE only if explicitly enabled (default: paper, even in the cloud)
if [ "$LIVE_TRADING" = "true" ]; then
  exec python -u -m src.supervisor --live
else
  exec python -u -m src.supervisor
fi
