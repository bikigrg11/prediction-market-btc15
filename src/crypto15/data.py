"""Market data feeds for the 15-minute BTC lab.

  * Coinbase public API  — BTC/ETH spot ticks (no key needed)
  * Yahoo Finance chart  — SPY/QQQ 1-minute closes (risk-on/off context)
  * Kalshi               — the live KXBTC15M window (strike, prices, expiry)
"""
from __future__ import annotations

import calendar
import logging
import math
import time

import requests

log = logging.getLogger(__name__)

_session = requests.Session()
_session.headers["User-Agent"] = "Mozilla/5.0 (crypto15-lab)"

_yahoo_cache: dict = {}


_idx_cache: dict = {}
KALSHI_FEED = ("https://kalshi-public-docs.s3.amazonaws.com/"
               "external/crypto/{}_current.json")


def kalshi_index(asset: str = "btc", max_age: float = 1.5) -> float | None:
    """Kalshi's own public second-by-second index feed — the exact number
    their chart shows and their crypto markets settle against. Free S3
    object, refreshed continuously. Returns the latest index value."""
    now = time.time()
    cached = _idx_cache.get(asset)
    if cached and now - cached[0] < max_age:
        return cached[1]
    try:
        r = _session.get(KALSHI_FEED.format(asset), timeout=6)
        r.raise_for_status()
        d = r.json()
        arr = d["timeseries"]["second"]
        anchor = d["candlesticks"]["1M"]["close"]
        # orientation isn't documented: the end nearer the live 1M close
        # is the newest sample
        val = arr[0] if abs(arr[0] - anchor) <= abs(arr[-1] - anchor) else arr[-1]
        _idx_cache[asset] = (now, float(val))
        return float(val)
    except Exception as e:
        log.debug("kalshi index %s: %s", asset, e)
        return cached[1] if cached and now - cached[0] < 15 else None


def kalshi_index_series(asset: str = "btc", max_age: float = 0.9):
    """Latest value + the trailing 60 second-by-second index values
    (oldest-first), for real-time charting."""
    now = time.time()
    cached = _idx_cache.get(asset + ":series")
    if cached and now - cached[0] < max_age:
        return cached[1]
    try:
        r = _session.get(KALSHI_FEED.format(asset), timeout=5)
        r.raise_for_status()
        d = r.json()
        arr = [float(x) for x in d["timeseries"]["second"]]
        anchor = d["candlesticks"]["1M"]["close"]
        if abs(arr[0] - anchor) <= abs(arr[-1] - anchor):
            arr.reverse()           # normalize to oldest-first
        out = {"ts": now, "value": arr[-1], "series": arr}
        _idx_cache[asset + ":series"] = (now, out)
        return out
    except Exception as e:
        log.debug("kalshi series %s: %s", asset, e)
        return cached[1] if cached else None


def kalshi_context(asset: str = "btc", spot: float = None,
                   max_age: float = 30.0) -> dict:
    """Bigger-picture context beyond the current 15-min window — the hourly
    view that signals whether a late reversal is likely. From btc_history's
    15M/1H candles. Returns:
      ret_1h        : 1-hour % return
      ret_4h        : 4-hour % return (broader trend)
      pos_in_1h     : where spot sits in the last hour's range (0=low,1=high)
      pos_in_4h     : same over 4 hours
      hourly_trend  : net/abs path over recent 15M closes (trendiness, [-1,1])
      from_vwap_1h  : spot distance from the hourly mean, in $ (extension)
    """
    now = time.time()
    cached = _idx_cache.get(asset + ":ctx")
    if cached and now - cached[0] < max_age:
        ctx = dict(cached[1])
    else:
        ctx = {"ret_1h": 0.0, "ret_4h": 0.0, "pos_in_1h": 0.5,
               "pos_in_4h": 0.5, "hourly_trend": 0.0, "from_vwap_1h": 0.0}
        try:
            r = _session.get(
                f"https://kalshi-public-docs.s3.amazonaws.com/external/crypto/{asset}_history.json",
                timeout=6)
            r.raise_for_status()
            d = r.json()
            c15 = d["candlesticks"].get("15M", [])
            closes = [c["close"] for c in c15 if c.get("close")]
            highs = [c["high"] for c in c15 if c.get("high")]
            lows = [c["low"] for c in c15 if c.get("low")]
            if len(closes) >= 16:
                h1 = closes[-4:]; h4 = closes[-16:]   # 4×15m=1h, 16×15m=4h
                ctx["ret_1h"] = (closes[-1] / h1[0] - 1) * 100 if h1[0] else 0
                ctx["ret_4h"] = (closes[-1] / h4[0] - 1) * 100 if h4[0] else 0
                hi1, lo1 = max(highs[-4:]), min(lows[-4:])
                hi4, lo4 = max(highs[-16:]), min(lows[-16:])
                cur = closes[-1]
                ctx["pos_in_1h"] = (cur - lo1) / (hi1 - lo1) if hi1 > lo1 else 0.5
                ctx["pos_in_4h"] = (cur - lo4) / (hi4 - lo4) if hi4 > lo4 else 0.5
                seg = closes[-8:]
                net = abs(seg[-1] - seg[0])
                path = sum(abs(seg[i] - seg[i - 1]) for i in range(1, len(seg)))
                ctx["hourly_trend"] = (net / path if path else 0) * (
                    1 if seg[-1] >= seg[0] else -1)
                vwap = sum(h1) / len(h1)
                ctx["from_vwap_1h"] = cur - vwap
            _idx_cache[asset + ":ctx"] = (now, dict(ctx))
        except Exception as e:
            log.debug("kalshi context %s: %s", asset, e)
            if cached:
                ctx = dict(cached[1])
    # spot-relative refresh of position if a fresher spot is supplied
    return ctx


def kalshi_vol_per_min(asset: str = "btc", max_age: float = 30.0) -> float | None:
    """Realistic per-minute volatility in dollars, from the actual 1-minute
    and 15-minute candle history (NOT the over-smoothed index series, which
    understates vol ~15x). Returns sigma_per_minute in price units."""
    now = time.time()
    cached = _idx_cache.get(asset + ":vol")
    if cached and now - cached[0] < max_age:
        return cached[1]
    try:
        r = _session.get(
            f"https://kalshi-public-docs.s3.amazonaws.com/external/crypto/{asset}_history.json",
            timeout=6)
        r.raise_for_status()
        d = r.json()
        c15 = d["candlesticks"].get("15M", [])
        closes = [c["close"] for c in c15[-48:] if c.get("close")]
        if len(closes) >= 8:
            # robust per-15min sigma: median |close-to-close move| / 0.674
            # (median-based -> resistant to the occasional huge-move window
            # that inflates plain stdev). This directly measures how far the
            # index travels in 15 minutes = exactly what the forecast needs.
            moves = sorted(abs(closes[i] - closes[i - 1])
                           for i in range(1, len(closes)))
            med = moves[len(moves) // 2]
            sd15 = med / 0.674
            sd_min = sd15 / (15 ** 0.5)
            _idx_cache[asset + ":vol"] = (now, sd_min)
            return sd_min
    except Exception as e:
        log.debug("kalshi vol %s: %s", asset, e)
    return cached[1] if cached else None


def coinbase_spot(product: str) -> float | None:
    # prefer the live websocket tick (sub-second fresh); REST as fallback
    from . import ws_feed
    live = ws_feed.get(product)
    if live is not None:
        return live
    try:
        r = _session.get(
            f"https://api.exchange.coinbase.com/products/{product}/ticker",
            timeout=8)
        r.raise_for_status()
        return float(r.json()["price"])
    except Exception as e:
        log.debug("coinbase %s: %s", product, e)
        return None


def yahoo_closes(symbol: str, max_age: float = 55.0) -> list[float]:
    """Last ~2h of 1-minute closes; cached so we hit Yahoo ~1x/min."""
    now = time.time()
    cached = _yahoo_cache.get(symbol)
    if cached and now - cached[0] < max_age:
        return cached[1]
    try:
        r = _session.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
            params={"interval": "1m", "range": "1d"}, timeout=8)
        r.raise_for_status()
        res = r.json()["chart"]["result"][0]
        closes = [c for c in res["indicators"]["quote"][0]["close"] if c]
        _yahoo_cache[symbol] = (now, closes[-130:])
        return closes[-130:]
    except Exception as e:
        log.debug("yahoo %s: %s", symbol, e)
        return cached[1] if cached else []


def kalshi_window(client) -> dict | None:
    """The currently-open 15-minute BTC market, or None."""
    try:
        ms = client.get_markets(series_ticker="KXBTC15M", status="open")
    except Exception as e:
        log.debug("kalshi window: %s", e)
        return None
    best = None
    for m in ms:
        if not m.has_two_sided_book:
            continue
        try:
            # close_time is when TRADING ends (the boundary Kalshi's app
            # counts down to); expected_expiration is ~5 min later when the
            # settlement value posts. All timing must use close_time.
            exp = calendar.timegm(time.strptime(
                m.close_time[:19], "%Y-%m-%dT%H:%M:%S"))
        except (ValueError, TypeError):
            continue
        if exp > time.time() and (best is None or exp < best["expiry"]):
            best = {
                "ticker": m.ticker, "expiry": exp,
                "strike": float(m.raw.get("floor_strike") or
                                m.raw.get("cap_strike") or 0),
                "strike_type": m.raw.get("strike_type"),
                "yes_bid": m.yes_bid, "yes_ask": m.yes_ask,
                "no_ask": m.no_ask, "no_bid": m.no_bid,
                "yes_bid_size": m.yes_bid_size,
                "yes_ask_size": m.yes_ask_size,
                "volume_24h": m.volume_24h,
            }
    return best


def pct_ret(series: list[float], lookback: int) -> float:
    """% return over the last `lookback` samples, 0 if not enough data."""
    if len(series) <= lookback or not series[-lookback - 1]:
        return 0.0
    return (series[-1] / series[-lookback - 1] - 1.0) * 100


def rolling_corr(a: list[float], b: list[float], n: int = 30) -> float:
    """Correlation of the last n 1-step returns of two price series."""
    if len(a) < n + 1 or len(b) < n + 1:
        return 0.0
    ra = [a[i] / a[i - 1] - 1 for i in range(len(a) - n, len(a))]
    rb = [b[i] / b[i - 1] - 1 for i in range(len(b) - n, len(b))]
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra))
    vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    if va * vb == 0:
        return 0.0
    return cov / (va * vb)
