"""Multi-horizon BTC direction forecaster (paper research, no trading).

The 15-min market is efficient — the model can't beat the price there. The open
question the user asked is whether LONGER horizons (1h / 4h / 24h) carry real,
predictable structure (trend, momentum, vol regimes, session effects) that could
support bigger, higher-margin directional bets.

This module answers that HONESTLY with data, before risking anything:
  * samples BTC every minute and keeps a rolling history,
  * every 15 min it opens a forecast for each horizon: features now + an online-
    model probability that BTC will be HIGHER after the horizon,
  * when the horizon elapses it resolves the forecast (up/down) and scores the
    model vs the naive base rate,
  * logs every resolved forecast to data/horizon_forecasts.jsonl and a live
    scoreboard to data/horizons_state.json (shown on the dashboard).

A horizon only becomes a TRADE candidate once it demonstrably beats the base
rate out-of-sample (same discipline as the 15-min gate). Until then: forecast
only. If longer horizons are also efficient, the scoreboard will show it — and
that's the honest answer, not a loss.
"""
from __future__ import annotations

import json
import logging
import math
import time
from collections import deque

from ..config import DATA_DIR
from . import data
from ..kalshi.client import KalshiClient

log = logging.getLogger("crypto15.horizons")

STATE_FILE = DATA_DIR / "horizons_state.json"
LOG_FILE = DATA_DIR / "horizon_forecasts.jsonl"

SAMPLE_SEC = 60                      # price sample cadence
FORECAST_EVERY = 15 * 60            # open a new forecast set every 15 min
HORIZONS = {"1h": 3600, "4h": 4 * 3600, "24h": 24 * 3600}
HIST_MAX = 24 * 60 + 30            # ~24h of 1-min samples
LR = 0.03
L2 = 5e-3

FEATURES = ["bias", "ret_15m", "ret_1h", "ret_4h", "vol_1h", "pos_24h",
            "accel", "hour_sin", "hour_cos", "dow"]

# --- live trading (user-authorised; auto-activates per horizon once PROVEN) ---
# A horizon only trades real money once it has beaten the naive base rate over
# enough resolved forecasts. Until then it stays paper, even with LIVE on.
LIVE_HORIZONS = False   # paused 2026-06-22 per user (only late_fav + reversion
                        # trade live). Forecaster keeps collecting data, no bets.
# KXBTC (hourly) is illiquid at the at-the-money strike; KXBTCD carries the
# liquid near-spot book. The liquid contract closes ~25-35 min out, so the 1h
# model trades it as a short-horizon directional bet (rough horizon match —
# refine once a horizon proves out and we see which market closes line up).
HZ_MARKETS = {"1h": "KXBTCD"}   # horizon -> Kalshi series with a liquid market
HZ_CLOSE_BAND = {"1h": (15, 65)}   # trade the market when this many min remain
MIN_PROVEN_N = 30               # resolved forecasts required before trading
MIN_PROVEN_EDGE = 0.005         # avg log-loss improvement vs base rate to qualify
MIN_TRADE_EDGE = 0.06           # forecaster prob must beat the market price by this
HZ_STAKE = 3.0                  # $ per horizon trade (small while it proves out)
HZ_LOSS_CAP = 12.0              # cumulative horizon-trade loss -> stop trading


def _fee(p, n):
    return round(0.07 * n * p * (1 - p), 2)


def _proven(sc) -> bool:
    """A horizon has earned the right to trade: enough resolved forecasts AND
    it genuinely beats the base rate (positive avg log-loss edge)."""
    n = sc.get("n", 0)
    if n < MIN_PROVEN_N:
        return False
    edge = (sc.get("ll_base", 0) - sc.get("ll_model", 0)) / n
    return edge >= MIN_PROVEN_EDGE


def _sig(z): return 1.0 / (1.0 + math.exp(-max(-30, min(30, z))))


class _Model:
    """Tiny online logistic model, one per horizon, persisted in the state."""
    def __init__(self, w=None):
        self.w = {k: (w or {}).get(k, 0.0) for k in FEATURES}

    def p_up(self, x):
        return _sig(sum(self.w[k] * x.get(k, 0.0) for k in FEATURES))

    def learn(self, x, up):
        g = self.p_up(x) - (1.0 if up else 0.0)
        for k in FEATURES:
            self.w[k] -= LR * (g * x.get(k, 0.0) + L2 * self.w[k])


def _features(hist):
    """hist: list of (ts, price), oldest→newest. Returns the feature dict."""
    if len(hist) < 60:
        return None
    now_t, now_p = hist[-1]

    def ret(mins):
        target = now_t - mins * 60
        for ts, p in reversed(hist):
            if ts <= target:
                return (now_p / p - 1.0) * 100 if p else 0.0
        return 0.0
    prices = [p for _, p in hist]
    lo, hi = min(prices), max(prices)
    rets1m = [prices[i] / prices[i - 1] - 1 for i in range(1, len(prices))
              if prices[i - 1]]
    vol1h = (sum(r * r for r in rets1m[-60:]) / max(1, len(rets1m[-60:]))) ** 0.5 * 100
    gm = time.gmtime(now_t)
    return {
        "bias": 1.0,
        "ret_15m": ret(15), "ret_1h": ret(60), "ret_4h": ret(240),
        "vol_1h": vol1h,
        "pos_24h": (now_p - lo) / (hi - lo) if hi > lo else 0.5,
        "accel": ret(15) - ret(60) / 4.0,
        "hour_sin": math.sin(2 * math.pi * gm.tm_hour / 24),
        "hour_cos": math.cos(2 * math.pi * gm.tm_hour / 24),
        "dow": gm.tm_wday / 6.0,
    }


def _load():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {"models": {}, "pending": [], "scores": {}}


def _save(st):
    DATA_DIR.mkdir(exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(st, f)
    tmp.replace(STATE_FILE)


def _score(st, hz, up, p_up):
    """Update the per-horizon scoreboard: accuracy, log-loss vs base rate."""
    sc = st["scores"].setdefault(hz, {"n": 0, "correct": 0, "up": 0,
                                      "ll_model": 0.0, "ll_base": 0.0})
    sc["n"] += 1
    sc["up"] += 1 if up else 0
    pred_up = p_up >= 0.5
    sc["correct"] += 1 if pred_up == up else 0
    eps = 1e-6
    y = 1.0 if up else 0.0
    base = max(eps, min(1 - eps, sc["up"] / sc["n"]))   # running base rate
    pm = max(eps, min(1 - eps, p_up))
    sc["ll_model"] += -(y * math.log(pm) + (1 - y) * math.log(1 - pm))
    sc["ll_base"] += -(y * math.log(base) + (1 - y) * math.log(1 - base))


import calendar


def _atm_market(client, series, band, spot):
    """The 'greater-than-~spot' market in `series` whose close is within `band`
    minutes from now, strike nearest spot and a tradeable two-sided book.
    Returns a dict or None."""
    try:
        ms = client.get_markets(series_ticker=series, status="open")
    except Exception:
        return None
    best = None
    for m in ms:
        if m.raw.get("strike_type") != "greater":
            continue
        strike = m.raw.get("floor_strike")
        if strike is None or m.yes_ask is None or not (0.05 < m.yes_ask < 0.95):
            continue
        try:
            close = calendar.timegm(time.strptime(
                m.close_time[:19], "%Y-%m-%dT%H:%M:%S"))
        except (ValueError, TypeError):
            continue
        left = (close - time.time()) / 60
        if not (band[0] <= left <= band[1]):
            continue
        d = abs(float(strike) - spot)
        if best is None or d < best["dist"]:
            best = {"ticker": m.ticker, "strike": float(strike), "dist": d,
                    "yes_ask": m.yes_ask, "no_ask": m.no_ask, "close": close}
    return best


def _trade_and_settle(st, client, models, hist, px):
    """Settle matured horizon trades, then place new ones for any PROVEN horizon
    whose live market shows a forecaster edge. Tiny stakes, own loss cap."""
    hp = st.setdefault("hz_pnl", {"pnl": 0.0, "n": 0, "wins": 0})
    st.setdefault("hz_trades", [])
    # settle
    still = []
    for t in st["hz_trades"]:
        if time.time() <= t["close"] + 300:
            still.append(t)
            continue
        try:
            mk = client._request("GET", f"/markets/{t['ticker']}")["market"]
        except Exception:
            still.append(t)
            continue
        if mk.get("result") not in ("yes", "no"):
            still.append(t)
            continue
        won = t["side"] == mk["result"]
        pnl = round(t["count"] * (1.0 if won else 0.0) - t["cost"], 2)
        hp["pnl"] = round(hp["pnl"] + pnl, 2)
        hp["n"] += 1
        hp["wins"] += 1 if won else 0
        log.warning("HORIZON SETTLE %s %s -> %s pnl %+.2f (total %+.2f)",
                    t["hz"], t["ticker"], mk["result"], pnl, hp["pnl"])
    st["hz_trades"] = still
    # trade (only proven horizons, with budget left)
    if not LIVE_HORIZONS or hp["pnl"] <= -HZ_LOSS_CAP or not px:
        return
    x = _features(list(hist))
    if not x:
        return
    for hz, series in HZ_MARKETS.items():
        if not _proven(st["scores"].get(hz, {})):
            continue
        m = _atm_market(client, series, HZ_CLOSE_BAND[hz], px)
        if not m or any(t["ticker"] == m["ticker"] for t in st["hz_trades"]):
            continue
        p_up = models[hz].p_up(x)   # P(BTC above ~strike at close)
        ya, na = m["yes_ask"], m["no_ask"]
        edge_yes = p_up - ya - _fee(ya, 1)
        edge_no = (1 - p_up) - na - _fee(na, 1)
        side, price = None, None
        if edge_yes >= MIN_TRADE_EDGE and edge_yes >= edge_no:
            side, price = "yes", ya
        elif edge_no >= MIN_TRADE_EDGE:
            side, price = "no", na
        if not side:
            continue
        n = max(1, int(HZ_STAKE / price))
        try:
            f = client.place_order(ticker=m["ticker"], action="buy",
                                   side=side, count=n, price_dollars=price)
            st["hz_trades"].append({
                "ticker": m["ticker"], "hz": hz, "side": side, "count": f,
                "cost": round(f * price + _fee(price, f), 2),
                "close": m["close"], "p_up": round(p_up, 3)})
            log.warning("HORIZON LIVE %s %s x%d @ %.2f p_up=%.2f %s",
                        hz, side.upper(), f, price, p_up, m["ticker"])
        except Exception as e:
            log.error("horizon order failed: %s", e)


def run():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(message)s")
    log.info("multi-horizon forecaster started (paper; live per-horizon once "
             "PROVEN, LIVE_HORIZONS=%s)", LIVE_HORIZONS)
    st = _load()
    models = {hz: _Model(st["models"].get(hz)) for hz in HORIZONS}
    client = KalshiClient("prod")
    hist = deque(maxlen=HIST_MAX)
    last_forecast = 0.0
    while True:
        t0 = time.time()
        try:
            px = data.kalshi_index("btc") or data.coinbase_spot("BTC-USD")
            if px:
                hist.append((int(t0), float(px)))

            # resolve any matured forecasts
            still = []
            for f in st["pending"]:
                if t0 >= f["resolve_ts"]:
                    # price at resolution = latest sample
                    up = px > f["price0"] if px else None
                    if up is None:
                        still.append(f)
                        continue
                    models[f["hz"]].learn(f["x"], up)
                    _score(st, f["hz"], up, f["p_up"])
                    rec = {"ts": int(t0), "hz": f["hz"], "t0": f["t0"],
                           "price0": f["price0"], "price1": round(px, 2),
                           "up": up, "p_up": round(f["p_up"], 4),
                           "correct": (f["p_up"] >= 0.5) == up}
                    try:
                        with open(LOG_FILE, "a") as fh:
                            fh.write(json.dumps(rec) + "\n")
                    except OSError:
                        pass
                else:
                    still.append(f)
            st["pending"] = still

            # open a new forecast set every 15 min
            if px and t0 - last_forecast >= FORECAST_EVERY and len(hist) >= 60:
                x = _features(list(hist))
                if x:
                    for hz, secs in HORIZONS.items():
                        st["pending"].append({
                            "hz": hz, "t0": int(t0), "price0": float(px),
                            "resolve_ts": int(t0) + secs,
                            "x": x, "p_up": models[hz].p_up(x)})
                    last_forecast = t0

            # settle matured horizon trades + place new ones (proven horizons)
            try:
                _trade_and_settle(st, client, models, hist, px)
            except Exception:
                log.exception("horizon trade/settle failed")

            st["models"] = {hz: m.w for hz, m in models.items()}
            st["updated"] = int(t0)
            st["btc"] = round(px, 2) if px else None
            _save(st)
        except Exception:
            log.exception("horizon tick failed")
        time.sleep(max(1.0, SAMPLE_SEC - (time.time() - t0)))


if __name__ == "__main__":
    run()
