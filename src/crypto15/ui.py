"""Dedicated dashboard for the 15-minute BTC lab — http://127.0.0.1:8788

    python -m src.crypto15.ui
"""
from __future__ import annotations

import os
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..config import DATA_DIR, PROJECT_ROOT
from . import data
from .model import MODEL_FILE, FEATURES

STATE_FILE = DATA_DIR / "crypto15_state.json"
TEMPLATE = PROJECT_ROOT / "src" / "templates" / "crypto15.html"
PORT = 8788


def _load(path: Path):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _open_trades(s: dict) -> list:
    """Currently-HELD positions (entered, not yet settled) across all open
    windows — so a fresh trade shows up on the dashboard the instant it's placed
    instead of only appearing in the ledger ~15 min later at settlement."""
    strat_of = {"late": "late_fav", "rev": "reversion",
                "grad": "graduated", "live": "model"}
    out = []
    for k, w in (s.get("windows") or {}).items():
        if w.get("settled"):
            continue
        for tag, strat in strat_of.items():
            side = w.get(tag + "_side")
            cnt = w.get(tag + "_count", 0)
            if not side or not cnt:
                continue
            cost = round(w.get(tag + "_cost", 0.0), 2)
            out.append({"ticker": k, "strat": strat, "side": side,
                        "count": cnt, "price": round(cost / cnt, 2),
                        "cost": cost})
    out.sort(key=lambda t: t["ticker"], reverse=True)
    return out


def _risk_outcome(s: dict) -> dict:
    """Key risk/outcome metrics for the Live page: max drawdown (lifetime + the
    portion since the current clean config), current drawdown from peak, peak
    P&L, win rate, and today's live P&L."""
    from .engine import _max_drawdown
    ser = list(s.get("pnl_series", []))
    # Lifetime P&L = pilot.pnl, the figure RECONCILED to real Kalshi cash (the
    # balance card uses this). pnl_series is the raw trade-sum curve; offset it
    # so it ends at the reconciled value — both cards then agree and the
    # drawdowns are measured on the same scale.
    pnl = round(s.get("pilot", {}).get("pnl",
                                       ser[-1] if ser else 0.0), 2)
    if ser:
        off = pnl - ser[-1]
        ser = [round(v + off, 2) for v in ser]
    max_dd, cur_dd = _max_drawdown(ser)
    # "since current config" = drawdown over the slice after the last config
    # reset marker (falls back to the recent tail if unmarked)
    cut = s.get("config_dd_from", max(0, len(ser) - 200))
    recent_dd, _ = _max_drawdown(ser[cut:])
    trades = s.get("trades", [])
    wins = sum(1 for t in trades if t.get("pnl", 0) > 0)
    n = len(trades)
    # today's live P&L
    import time as _t
    today = _t.strftime("%Y-%m-%d", _t.gmtime())
    today_pnl = round(sum(t.get("pnl", 0) for t in trades
                          if t.get("live") and _t.strftime(
                              "%Y-%m-%d", _t.gmtime(t.get("ts", 0))) == today), 2)
    return {
        "max_dd": max_dd, "recent_dd": recent_dd, "cur_dd": cur_dd,
        "peak": round(max(ser), 2) if ser else 0.0,
        "pnl": pnl,
        "win_rate": round(wins / n, 3) if n else None, "n": n,
        "today_pnl": today_pnl,
    }


def _sizing_snapshot(st: dict) -> list:
    """Each strategy's current adaptive fraction + recent ROI. Calls the engine's
    _adaptive_fraction directly (single source of truth — no duplicated constants
    that could drift from the engine)."""
    from .engine import _adaptive_fraction, ADAPT_WINDOW
    out = []
    sh = st.get("size_hist", {})
    for strat in ("late_fav", "graduated", "reversion", "model"):
        h = sh.get(strat, [])
        recent = h[-ADAPT_WINDOW:]
        csum = sum(x[1] for x in recent)
        roi = (sum(x[0] for x in recent) / csum) if csum > 0 else 0.0
        out.append({"strat": strat, "frac": _adaptive_fraction(st, strat),
                    "roi": round(roi, 4), "n": len(h)})
    return out


def build_horizons() -> dict:
    """Multi-horizon forecaster scoreboard for the dashboard: per-horizon
    accuracy and whether the model beats the naive base rate (log-loss)."""
    st = _load(DATA_DIR / "horizons_state.json") or {}
    TRADEABLE = {"1h"}   # horizons that have a wired Kalshi market
    rows = []
    for hz in ("1h", "4h", "24h"):
        sc = (st.get("scores") or {}).get(hz)
        if not sc or sc.get("n", 0) == 0:
            rows.append({"hz": hz, "n": 0, "has_market": hz in TRADEABLE})
            continue
        n = sc["n"]
        edge = (sc["ll_base"] - sc["ll_model"]) / n
        proven = n >= 30 and edge >= 0.005
        rows.append({
            "hz": hz, "n": n,
            "accuracy": round(sc["correct"] / n, 3),
            "up_rate": round(sc["up"] / n, 3),
            "ll_model": round(sc["ll_model"] / n, 4),
            "ll_base": round(sc["ll_base"] / n, 4),
            "edge": round(edge, 4),             # >0 = beats the base rate
            "proven": proven,                   # earned the right to trade
            "has_market": hz in TRADEABLE,
        })
    hp = st.get("hz_pnl", {})
    return {"updated": st.get("updated"), "btc": st.get("btc"),
            "pending": len(st.get("pending", [])), "horizons": rows,
            "live_trades": len(st.get("hz_trades", [])),
            "hz_pnl": round(hp.get("pnl", 0.0), 2), "hz_n": hp.get("n", 0)}


def build_learning() -> dict:
    """Snapshot of the self-learning gate for the Learning tab: the discovery
    funnel, candidate leaderboard, and what each candidate still needs to
    graduate. Reads only the gate's own output files."""
    from . import gate_config as G
    report = _load(DATA_DIR / "gate_report.json") or {}
    reg = _load(DATA_DIR / "candidates.json") or {"candidates": {}}
    cands = reg.get("candidates", {})
    wf = DATA_DIR / "windows.jsonl"
    try:
        nwin = sum(1 for _ in open(wf)) if wf.exists() else 0
    except OSError:
        nwin = 0
    states = {"SHADOW": 0, "GRADUATED": 0, "RETIRED": 0, "DISCOVERED": 0}
    rows = []
    for c in cands.values():
        st = c.get("state", "?")
        states[st] = states.get(st, 0) + 1
        m = c.get("stats", {})
        rows.append({
            "state": st, "action": c.get("action"),
            "hypothesis": c.get("hypothesis"),
            "n_fired": m.get("n_fired", 0), "n_oos": m.get("n_oos", 0),
            "edge": m.get("edge"), "mean_pnl": m.get("mean_pnl"),
            "pval": m.get("pval"), "stable_blocks": m.get("stable_blocks"),
            "eligible": m.get("eligible", False),
        })
    rows.sort(key=lambda r: (r["edge"] if r["edge"] is not None else -9),
              reverse=True)
    brain = _load(DATA_DIR / "brain_insights.json") or {}
    st = _load(STATE_FILE) or {}
    grad_live = []
    for cid, r in (st.get("grad_live") or {}).items():
        grad_live.append({"id": cid, "hyp": r.get("hyp", ""),
                          "live_n": r.get("live_n", 0),
                          "live_pnl": round(r.get("live_pnl", 0.0), 2),
                          "wins": r.get("wins", 0)})
    grad_live.sort(key=lambda r: r["live_pnl"], reverse=True)
    sizing = _sizing_snapshot(st)
    return {
        "ts": report.get("ts"),
        "execution": "LIVE" if G.LIVE_EXECUTION else "OFF (paper-only)",
        "windows": nwin,
        "summary": report.get("summary", {}),
        "states": states,
        "candidates": rows[:24],
        "grad_live": grad_live,
        "sizing": sizing,
        "brain": {"insights": brain.get("insights", []),
                  "calibration": brain.get("calibration", []),
                  "regimes": brain.get("regimes", {}),
                  "generated": brain.get("generated")},
        "config": {"min_oos": G.MIN_OOS_WINDOWS,
                   "min_edge": G.MIN_NET_EDGE_PER_WINDOW,
                   "min_stable": G.MIN_STABLE_BLOCKS,
                   "n_stable": G.N_STABLE_BLOCKS},
    }


def build_state() -> dict:
    s = _load(STATE_FILE) or {"ticks": [], "windows": {}, "trades": [],
                              "pnl_series": [0.0], "cash": 200.0}
    model = _load(MODEL_FILE) or {"w": {}, "scores": []}
    ticks = s["ticks"]
    btc_series = [[t["ts"], t["btc"]] for t in ticks if t.get("btc")]

    # the currently-trading window, exactly as the engine last saw it
    cur = s.get("current")
    win = None
    if cur and cur["expiry"] > time.time():
        win = {**s["windows"].get(cur["ticker"], {}), **cur}
    last_tick = ticks[-1] if ticks else {}

    scores = model.get("scores", [])
    recent = scores[-100:]
    readiness = {
        "settled": len(scores),
        "model_ll": round(sum(x[0] for x in recent) / len(recent), 4) if recent else None,
        "market_ll": round(sum(x[1] for x in recent) / len(recent), 4) if recent else None,
        "brier": round(sum((x[2] if len(x) > 2 else 0) for x in recent) / len(recent), 4) if recent else None,
    }
    readiness["ready"] = (len(scores) >= 100 and recent and
                          readiness["model_ll"] < readiness["market_ll"])
    readiness["edge_vs_market"] = (round(readiness["market_ll"] - readiness["model_ll"], 4)
                                   if recent else None)
    # reliability curve from stored bins
    rel = []
    for i in range(10):
        b = model.get("reliability", {}).get(str(i), [0, 0, 0])
        if b[2] >= 3:
            rel.append({"pred": round(b[0] / b[2], 3),
                        "actual": round(b[1] / b[2], 3), "n": b[2]})
    # feature importance = |weight| × feature spread over buffer
    buf = model.get("buffer", [])[-500:]
    weights = model.get("w", {})
    importance = {}
    for k in FEATURES:
        if k == "bias":
            continue
        vals = [xi.get(k, 0.0) for xi, _ in buf] if buf else []
        if vals:
            mn = sum(vals) / len(vals)
            sd = (sum((v - mn) ** 2 for v in vals) / len(vals)) ** 0.5
        else:
            sd = 1.0
        importance[k] = round(abs(weights.get(k, 0.0)) * (sd or 1.0), 4)

    btc = [t["btc"] for t in ticks if t.get("btc")]
    eth = [t["eth"] for t in ticks if t.get("eth")]
    corr = {
        "eth": round(data.rolling_corr(btc, eth, 30), 2) if len(btc) > 31 else 0,
        "spy": round(data.rolling_corr(btc[-62::2], data.yahoo_closes("SPY")[-31:], 30), 2),
        "qqq": round(data.rolling_corr(btc[-62::2], data.yahoo_closes("QQQ")[-31:], 30), 2),
    }
    wins = [t for t in s["trades"] if t["pnl"] > 0]

    # per-strategy P&L breakdown from the trade ledger
    bystrat = {}
    for t in s["trades"]:
        st = t.get("strat", "model")
        a = bystrat.setdefault(st, {"n": 0, "wins": 0, "pnl": 0.0})
        a["n"] += 1
        a["wins"] += 1 if t["pnl"] > 0 else 0
        a["pnl"] = round(a["pnl"] + t["pnl"], 2)

    # equity curve + max drawdown
    ps = s.get("pnl_series", [0.0])
    peak, maxdd = ps[0], 0.0
    for v in ps:
        peak = max(peak, v)
        maxdd = max(maxdd, peak - v)

    an = s.get("analytics", {"by_dist": {}, "by_time": {}})

    # learning curve: rolling model vs market log-loss over windows
    import math as _m
    curve = []
    W = 8
    for i in range(W, len(scores) + 1):
        chunk = scores[i - W:i]
        curve.append({
            "i": i,
            "model": round(sum(x[0] for x in chunk) / W, 3),
            "market": round(sum(x[1] for x in chunk) / W, 3)})

    # "why this prediction": decompose the current window's call into the
    # market baseline + each feature's push (in probability points)
    why = None
    wrec = s.get("windows", {}).get((cur or {}).get("ticker"), {})
    fx = wrec.get("features")
    if fx and weights:
        base_logit = _m.log(max(1e-5, min(1 - 1e-5, fx.get("market_p", 0.5))) /
                            (1 - max(1e-5, min(1 - 1e-5, fx.get("market_p", 0.5)))))
        contribs = []
        for k in FEATURES:
            if k in ("market_p", "bias"):
                continue
            c = weights.get(k, 0.0) * fx.get(k, 0.0)
            if abs(c) > 0.01:
                contribs.append({"feat": k, "push": round(c, 3)})
        contribs.sort(key=lambda d: -abs(d["push"]))
        final = 1 / (1 + _m.exp(-(base_logit + sum(c["push"] for c in contribs)
                                  + weights.get("bias", 0.0))))
        why = {"market_p": round(fx.get("market_p", 0.5), 3),
               "model_p": round(final, 3),
               "contribs": contribs[:6]}

    # predictions ledger: recent settled windows, model vs market vs outcome
    preds = []
    for w in sorted(s.get("windows", {}).values(),
                    key=lambda x: x.get("expiry", 0), reverse=True):
        if w.get("settled") and w.get("model_p") is not None:
            mp = w.get("model_p"); kp = w.get("market_p", 0.5); res = w.get("result")
            yes = res == "yes"
            preds.append({
                "ticker": w["ticker"].split("-")[-2],
                "model_p": round(mp, 2), "market_p": round(kp, 2),
                "result": res,
                "model_right": (mp >= 0.5) == yes,
                "market_right": (kp >= 0.5) == yes})
        if len(preds) >= 12:
            break

    return {
        "ts": int(time.time()),
        "btc": last_tick.get("btc"),
        "rti_basis": s.get("rti_basis", 0.0),
        "series": btc_series[-360:],
        "window": win and {
            "ticker": win["ticker"], "strike": win["strike"],
            "expiry": win["expiry"],
            "yes_bid": last_tick.get("yes_bid"),
            "yes_ask": last_tick.get("yes_ask"),
            "model_p": win.get("model_p"), "market_p": win.get("market_p"),
            "side": win.get("side"), "price": win.get("price"),
            "count": win.get("count"), "edge": win.get("edge"),
            "decided": win.get("decided", False),
            "live_side": win.get("live_side"),
            "live_count": win.get("live_count"),
        },
        "cash": s["cash"], "pnl_series": s["pnl_series"][-300:],
        # REAL account reconciliation
        "live_balance": s.get("bankroll"),
        "balance_log": list(reversed(s.get("balance_log", [])[-20:])),
        "baseline": s.get("pnl_baseline"),
        "sizing": _sizing_snapshot(s),
        "risk": _risk_outcome(s),
        "open_trades": _open_trades(s),
        "trades": list(reversed(s["trades"][-30:])),
        "n_trades": len(s["trades"]), "n_wins": len(wins),
        "readiness": readiness,
        "pilot": s.get("pilot", {"pnl": 0.0, "trades": 0, "stopped": False}),
        "tier": s.get("tier", 0),
        "shadow": s.get("shadow", {"n": 0, "wins": 0, "pnl": 0.0}),
        "late_fav": s.get("late_fav", {"n": 0, "wins": 0, "pnl": 0.0}),
        "lessons": list(reversed(s.get("lessons", [])[-10:])),
        "activity": list(reversed(s.get("activity", [])[-120:])),
        "params": s.get("params", {}),
        "tune_log": list(reversed(s.get("tune_log", [])[-8:])),
        "fav_calib": s.get("fav_calib", {}),
        "longshot": dict(sorted(s.get("longshot", {}).items(),
                                key=lambda kv: -kv[1]["pnl"])[:12]),
        "curve": curve[-60:],
        "why": why,
        "preds": preds,
        "dims": dict(sorted(
            ((k, v) for k, v in s.get("dims", {}).items() if v["n"] >= 5),
            key=lambda kv: kv[1]["wins"] / kv[1]["n"])[:12]),
        "weights": {k: round(weights.get(k, 0.0), 3) for k in FEATURES},
        "importance": dict(sorted(importance.items(), key=lambda kv: -kv[1])),
        "reliability": rel,
        "bystrat": bystrat,
        "drawdown": round(maxdd, 2),
        "by_dist": dict(sorted(an.get("by_dist", {}).items())),
        "by_time": dict(sorted(an.get("by_time", {}).items(),
                               key=lambda kv: int(kv[0].rstrip("m")))),
        "corr": corr,
    }


def _check_auth(handler) -> bool:
    """HTTP Basic Auth gate. Open if no DASH_PASSWORD is set (local dev);
    required in the cloud where the secret is set."""
    import base64
    pw = os.getenv("DASH_PASSWORD")
    if not pw:
        return True
    hdr = handler.headers.get("Authorization", "")
    if hdr.startswith("Basic "):
        try:
            _, _, given = base64.b64decode(hdr[6:]).decode().partition(":")
            if given == pw:
                return True
        except Exception:
            pass
    handler.send_response(401)
    handler.send_header("WWW-Authenticate", 'Basic realm="Kalshi Desk"')
    handler.send_header("Content-Length", "0")
    handler.end_headers()
    return False


def serve(port: int = PORT):
    from .. import singleton
    singleton.acquire("crypto15-ui")   # one holder of the port
    html = TEMPLATE.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # unauthenticated health check for Fly's proxy (no data exposed)
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if not _check_auth(self):
                return
            # raw research data download — the per-window JSONL for offline
            # analysis (pandas etc.). Password-protected.
            if self.path in ("/research.jsonl", "/activity.jsonl"):
                fname = ("window_research.jsonl" if "research" in self.path
                         else "activity_log.jsonl")
                path = DATA_DIR / fname
                body = path.read_bytes() if path.exists() else b""
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Disposition",
                                 f"attachment; filename={fname}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/api/spot"):
                # second-by-second official index + a forward projection cone
                s = _load(STATE_FILE) or {}
                cur = s.get("current") or {}
                spot = data.kalshi_index_series("btc") or {}
                arr = spot.get("series", [])
                val = spot.get("value")
                strike = cur.get("strike")
                expiry = cur.get("expiry")
                proj = None
                if val:
                    import math as _m
                    # realistic per-minute vol from actual candles (the index
                    # second-series understates vol ~15x — see kalshi_vol_per_min)
                    sd_min = data.kalshi_vol_per_min("btc") or 12.0
                    tleft_min = max(((expiry or time.time()) - time.time()) / 60, 0.05)
                    sd_T = sd_min * (tleft_min ** 0.5)       # diffusion to expiry
                    prob_above = None
                    if strike and sd_T > 0:
                        z = (val - strike) / sd_T
                        prob_above = 0.5 * (1 + _m.erf(z / _m.sqrt(2)))
                    proj = {
                        "sd_min": round(sd_min, 2),
                        "sd_to_expiry": round(sd_T, 1),
                        "band1": round(sd_T, 1), "band2": round(2 * sd_T, 1),
                        "prob_above": round(prob_above, 3) if prob_above is not None else None,
                        "t_expiry": expiry,
                    }
                wrec = s.get("windows", {}).get(cur.get("ticker"), {})
                body = json.dumps({
                    "ts": time.time(), "value": val,
                    "series": arr, "strike": strike, "expiry": expiry,
                    "model_p": wrec.get("model_p"),
                    "proj": proj,
                }).encode()
                ctype = "application/json"
            elif self.path.startswith("/api/horizons"):
                body = json.dumps(build_horizons()).encode()
                ctype = "application/json"
            elif self.path.startswith("/api/learning"):
                body = json.dumps(build_learning()).encode()
                ctype = "application/json"
            elif self.path.startswith("/api"):
                body = json.dumps(build_state()).encode()
                ctype = "application/json"
            elif self.path == "/":
                body, ctype = html, "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    host = os.getenv("DASH_HOST", "127.0.0.1")   # 0.0.0.0 in container
    print(f"crypto15 lab dashboard: http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    serve()
