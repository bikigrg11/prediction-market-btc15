"""Kalshi REST client.

Public market-data endpoints work without credentials. Portfolio and order
endpoints require the RSA private key (see secrets/README.md).
"""
from __future__ import annotations

import logging
import time
import uuid

import requests

from ..config import API_KEY_ID, BASE_URLS, PRIVATE_KEY_PATH
from .auth import KalshiSigner
from .models import Event, Market

log = logging.getLogger(__name__)

MIN_REQUEST_INTERVAL = 0.11  # stay under Kalshi's basic-tier rate limit


class KalshiClient:
    def __init__(self, environment: str = "prod"):
        self.base_url = BASE_URLS[environment]
        self.session = requests.Session()
        self._last_request = 0.0
        self._signer: KalshiSigner | None = None

    # -- plumbing ----------------------------------------------------------

    def _signer_or_raise(self) -> KalshiSigner:
        if self._signer is None:
            self._signer = KalshiSigner(API_KEY_ID, PRIVATE_KEY_PATH)
        return self._signer

    def _request(self, method: str, path: str, *, params=None, json=None, auth=False):
        wait = MIN_REQUEST_INTERVAL - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        url = self.base_url + path
        headers = {}
        if auth:
            # signed path must include the /trade-api/v2 prefix, no query string
            headers = self._signer_or_raise().headers(method, "/trade-api/v2" + path)
        for attempt in range(3):
            self._last_request = time.monotonic()
            resp = self.session.request(
                method, url, params=params, json=json, headers=headers, timeout=15
            )
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"{method} {path} -> {resp.status_code}: {resp.text[:300]}"
                )
            return resp.json()
        raise RuntimeError(f"{method} {path} rate-limited after retries")

    # -- public market data ------------------------------------------------

    def get_markets(self, *, series_ticker=None, event_ticker=None,
                    status="open", limit=1000) -> list[Market]:
        params = {"limit": limit}
        if status:
            params["status"] = status
        if series_ticker:
            params["series_ticker"] = series_ticker
            params["mve_filter"] = "exclude"
        if event_ticker:
            params["event_ticker"] = event_ticker
        markets, cursor = [], None
        while True:
            if cursor:
                params["cursor"] = cursor
            data = self._request("GET", "/markets", params=params)
            markets += [Market.from_api(m) for m in data.get("markets", [])]
            cursor = data.get("cursor")
            if not cursor or not data.get("markets"):
                return markets

    def get_event(self, event_ticker: str) -> Event:
        data = self._request(
            "GET", f"/events/{event_ticker}", params={"with_nested_markets": "true"}
        )
        return Event.from_api(data.get("event", {}))

    def get_events(self, series_ticker: str, status="open") -> list[Event]:
        events, cursor = [], None
        while True:
            params = {
                "series_ticker": series_ticker,
                "with_nested_markets": "true",
                "limit": 200,
            }
            if status:
                params["status"] = status
            if cursor:
                params["cursor"] = cursor
            data = self._request("GET", "/events", params=params)
            events += [Event.from_api(e) for e in data.get("events", [])]
            cursor = data.get("cursor")
            if not cursor or not data.get("events"):
                return events

    def get_orderbook(self, ticker: str) -> dict:
        return self._request("GET", f"/markets/{ticker}/orderbook")

    def get_candlesticks(self, series_ticker: str, market_ticker: str,
                         start_ts: int, end_ts: int,
                         period_interval: int = 60) -> list[dict]:
        data = self._request(
            "GET",
            f"/series/{series_ticker}/markets/{market_ticker}/candlesticks",
            params={"start_ts": start_ts, "end_ts": end_ts,
                    "period_interval": period_interval})
        return data.get("candlesticks", [])

    # -- authenticated: portfolio & orders ----------------------------------

    def get_balance(self) -> dict:
        return self._request("GET", "/portfolio/balance", auth=True)

    def get_positions(self) -> dict:
        return self._request("GET", "/portfolio/positions", auth=True)

    def get_orders(self, status="resting") -> dict:
        return self._request(
            "GET", "/portfolio/orders", params={"status": status}, auth=True
        )

    def place_order(self, *, ticker: str, action: str, side: str, count: int,
                    price_dollars: float, post_only: bool = False,
                    expiration_ts: int | None = None) -> int:
        """Place an order on Kalshi's V2 single-book order entry endpoint
        (POST /portfolio/events/orders). Kalshi deprecated the legacy
        yes/no + cents body (410). The V2 book is the YES book: a `bid` buys
        YES, an `ask` sells YES — and buying NO is selling YES at (1 − price).

          buy  YES @ p  -> bid  @ p
          buy  NO  @ p  -> ask  @ (1 − p)   (short YES == long NO)
          sell YES @ p  -> ask  @ p
          sell NO  @ p  -> bid  @ (1 − p)

        Returns the number of contracts actually FILLED (immediate-or-cancel,
        so it takes liquidity now or not at all). Raises if nothing filled, so
        callers never record a phantom position.
        """
        assert action in ("buy", "sell") and side in ("yes", "no")
        if action == "buy":
            book_side = "bid" if side == "yes" else "ask"
        else:
            book_side = "ask" if side == "yes" else "bid"
        book_price = price_dollars if side == "yes" else (1.0 - price_dollars)
        # Make BUY orders marketable: bidding exactly AT the ask fails on thin
        # books (verified live) — cross the spread by a few cents so the IOC
        # takes liquidity. IOC fills at the best resting level (price
        # improvement), so this just guarantees the cross, it doesn't overpay
        # in the normal case.
        if action == "buy":
            CROSS = 0.03
            book_price += CROSS if book_side == "bid" else -CROSS
        # Kalshi crypto books trade in sub-penny ticks (e.g. 0.098) — preserve
        # precision (V2 accepts up to 6 decimals); only clamp to the valid band.
        book_price = min(0.999, max(0.001, round(book_price, 4)))
        body = {
            "ticker": ticker,
            "client_order_id": str(uuid.uuid4()),
            "side": book_side,
            "count": str(int(count)),
            "price": f"{book_price:.4f}",
            "time_in_force": ("good_till_canceled" if post_only
                              else "immediate_or_cancel"),
            "self_trade_prevention_type": "taker_at_cross",
        }
        if post_only:
            body["post_only"] = True
        if expiration_ts:
            body["expiration_time"] = expiration_ts
        # ABSOLUTE BACKSTOP: never let the position in one market exceed this,
        # no matter what the fill-detection does. IOC fills propagate to the
        # positions API slower than we can poll, so a filled order can look
        # failed and the caller can re-fire — this hard cap bounds any such
        # runaway to a few contracts instead of the −61 we hit on 2026-06-19.
        MAX_POS = 22   # fits ~10%/trade (~$12 ≈ up to ~18 contracts) + headroom
        before = self._signed_position(ticker)
        if not post_only and abs(before) + int(count) > MAX_POS:
            raise RuntimeError(
                f"position cap: already {before} on {ticker}, refusing +{count}")
        log.info("LIVE ORDER %s", body)
        # IOC fills are reported ASYNC — the create response shows fill_count 0
        # even when the order fills — so confirm the REAL fill by the change in
        # our signed position. Never trust the immediate count: a filled order
        # that looks failed makes the caller retry into a runaway accumulation.
        self._request("POST", "/portfolio/events/orders", json=body, auth=True)
        if post_only:
            return int(count)            # resting maker order: fill not measured
        want_up = (book_side == "bid")   # bid raises position, ask lowers it
        for _ in range(10):
            time.sleep(0.5)
            delta = self._signed_position(ticker) - before
            if delta != 0:
                if (delta > 0) == want_up:
                    return abs(delta)
                raise RuntimeError(
                    f"order filled WRONG direction: delta {delta} (want "
                    f"{'+' if want_up else '-'}) on {ticker}")
        raise RuntimeError(
            f"order did not fill (IOC) for {ticker} {book_side}@{book_price}")

    def _signed_position(self, ticker: str) -> int:
        """Current signed position in a market (+ long YES, − long NO), read
        from the V2 `position_fp` field. 0 if none / on any error."""
        try:
            for p in self.get_positions().get("market_positions", []):
                if p.get("ticker") == ticker:
                    return int(float(p.get("position_fp", "0") or 0))
        except Exception:
            pass
        return 0

    def cancel_order(self, order_id: str) -> dict:
        return self._request("DELETE", f"/portfolio/orders/{order_id}", auth=True)
