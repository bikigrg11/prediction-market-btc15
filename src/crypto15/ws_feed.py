"""Real-time spot via Coinbase's free WebSocket feed.

The staleness problem was never Coinbase's data — it was REST polling every
10 seconds. The exchange streams every trade tick over
wss://ws-feed.exchange.coinbase.com for free, no key. This module keeps the
latest BTC/ETH price in memory (sub-second fresh) on a daemon thread, with
automatic reconnect. data.coinbase_spot() falls back to REST if the socket
is silent for more than a few seconds.
"""
from __future__ import annotations

import json
import logging
import threading
import time

log = logging.getLogger(__name__)

_latest: dict = {}          # product -> (price, monotonic_ts)
_started = False
_lock = threading.Lock()

WS_URL = "wss://ws-feed.exchange.coinbase.com"
PRODUCTS = ["BTC-USD", "ETH-USD"]
FRESH_SECONDS = 5.0


def get(product: str) -> float | None:
    """Latest streamed price, or None if the socket isn't fresh."""
    v = _latest.get(product)
    if v and time.monotonic() - v[1] <= FRESH_SECONDS:
        return v[0]
    return None


def _run():
    try:
        import websocket  # websocket-client
    except ImportError:
        log.warning("websocket-client not installed — staying on REST polling")
        return
    sub = json.dumps({"type": "subscribe", "product_ids": PRODUCTS,
                      "channels": ["ticker"]})
    while True:
        try:
            ws = websocket.create_connection(WS_URL, timeout=10)
            ws.send(sub)
            log.info("coinbase websocket connected (%s)", ",".join(PRODUCTS))
            ws.settimeout(30)
            while True:
                msg = json.loads(ws.recv())
                if msg.get("type") == "ticker" and msg.get("price"):
                    _latest[msg["product_id"]] = (float(msg["price"]),
                                                  time.monotonic())
        except Exception as e:
            log.warning("websocket dropped (%s) — reconnecting in 3s", e)
            time.sleep(3)


def start():
    global _started
    with _lock:
        if _started:
            return
        _started = True
    threading.Thread(target=_run, daemon=True, name="cb-ws").start()
