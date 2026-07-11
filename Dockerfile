# Kalshi CRYPTO auto-trader (BTC 15-min lab) — 24/7 container image for Fly.io.
# The sports / World Cup desk is a separate app (../sports-desk).
FROM python:3.12-slim

WORKDIR /app

# system deps for cryptography wheels are already in slim; just pip
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

# data/ holds the learning JSON + state; mounted as a volume so it persists
RUN mkdir -p data secrets

# crypto15 lab dashboard
EXPOSE 8788

# entrypoint writes secrets from env, then launches the supervisor
ENTRYPOINT ["./entrypoint.sh"]
