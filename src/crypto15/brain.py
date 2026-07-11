"""The brain: learns from the settled-window store and past trades, and writes
plain-English insights + a calibration/regime map (spec: "a brain that can learn
from the logs and the past trades").

It answers three questions from history, fee-aware:
  1. CALIBRATION — at each market price, how often does YES actually settle? Where
     is the market biased (favorite-longshot effect)?
  2. REGIMES — bucketed by distance-to-strike, volatility, hour-of-day and
     hourly-range position, is betting the favorite +EV after fees?
  3. TREND — is the recent slice behaving like the older slice, or has something
     shifted (decay watch)?

Output: data/brain_insights.json, surfaced on the dashboard. It does NOT place
trades — it informs the candidate generator and the human.
"""
from __future__ import annotations

import json
import time

from ..config import DATA_DIR
from . import candidates as C
from . import features as F

INSIGHTS_FILE = DATA_DIR / "brain_insights.json"
FEE = lambda p: 0.07 * p * (1 - p)


def _bucket_calibration(views: list[dict]) -> list[dict]:
    """P(YES) actual vs implied, in 0.05 market-price buckets."""
    bins: dict[int, list[int]] = {}
    for v in views:
        b = int(round(v["mp"] / 0.05))
        bins.setdefault(b, [0, 0])
        bins[b][0] += v["y"]
        bins[b][1] += 1
    out = []
    for b in sorted(bins):
        yes, n = bins[b]
        if n < 8:
            continue
        implied = b * 0.05
        actual = yes / n
        out.append({"price": round(implied, 2), "actual": round(actual, 3),
                    "n": n, "bias": round(actual - implied, 3)})
    return out


def _regime_ev(views: list[dict], key, label_fn) -> list[dict]:
    """Favorite-bet net EV per contract (after fee), grouped by a regime key."""
    groups: dict = {}
    for v in views:
        g = key(v)
        if g is None:
            continue
        groups.setdefault(g, [])
        groups[g].append(C.baseline_net_pnl(v))
    out = []
    for g, pnls in groups.items():
        if len(pnls) < 12:
            continue
        ev = sum(pnls) / len(pnls)
        wins = sum(1 for v in views if key(v) == g and v["won_fav"])
        out.append({"regime": label_fn(g), "ev": round(ev, 4),
                    "n": len(pnls), "win_rate": round(wins / len(pnls), 3)})
    return sorted(out, key=lambda r: r["ev"], reverse=True)


def analyze() -> dict:
    recs = F.load()
    views = [v for v in (C.window_view(r) for r in recs) if v]
    views.sort(key=lambda v: v["ts"])
    n = len(views)
    if n < 30:
        out = {"generated": int(time.time()), "n_windows": n,
               "insights": [f"Only {n} settled windows — the brain needs more "
                            f"history before it can find anything trustworthy."],
               "calibration": [], "regimes": {}}
        _write(out)
        return out

    calib = _bucket_calibration(views)
    by_dist = _regime_ev(views, lambda v: round(v["abs_dist_sd"]),
                         lambda g: f"{g}σ from strike")
    vmed = sorted(v["vol15"] for v in views)[n // 2]
    by_vol = _regime_ev(views, lambda v: "high" if v["vol15"] >= vmed else "low",
                        lambda g: f"{g} volatility")
    by_pos = _regime_ev(
        views, lambda v: ("low" if v["pos_in_1h"] <= 0.25 else
                          "high" if v["pos_in_1h"] >= 0.75 else "mid"),
        lambda g: f"hourly-range {g}")

    insights = []
    # calibration bias
    for c in calib:
        if abs(c["bias"]) >= 0.06 and c["n"] >= 15:
            d = "UNDER" if c["bias"] > 0 else "OVER"
            insights.append(
                f"At {c['price']:.0%} the market is {d}priced: YES actually "
                f"settles {c['actual']:.0%} (n={c['n']}, {c['bias']:+.0%}).")
    # best / worst favorite regime
    if by_dist:
        best = by_dist[0]
        if best["ev"] > 0:
            insights.append(
                f"Favorites are most profitable at {best['regime']}: "
                f"{best['ev']:+.3f}/contract after fees, "
                f"{best['win_rate']:.0%} win (n={best['n']}).")
        worst = by_dist[-1]
        if worst["ev"] < 0:
            insights.append(
                f"Favorites LOSE at {worst['regime']}: {worst['ev']:+.3f}/"
                f"contract (n={worst['n']}) — fees beat the thin edge.")
    for grp, lbl in ((by_vol, "volatility"), (by_pos, "hourly position")):
        if len(grp) >= 2 and grp[0]["ev"] - grp[-1]["ev"] >= 0.02:
            insights.append(
                f"By {lbl}: '{grp[0]['regime']}' ({grp[0]['ev']:+.3f}) beats "
                f"'{grp[-1]['regime']}' ({grp[-1]['ev']:+.3f}).")
    # trend / decay: compare recent third vs older two-thirds on favorite EV
    cut = (2 * n) // 3
    old_ev = sum(C.baseline_net_pnl(v) for v in views[:cut]) / max(1, cut)
    new_ev = sum(C.baseline_net_pnl(v) for v in views[cut:]) / max(1, n - cut)
    insights.append(
        f"Favorite edge trend: older {old_ev:+.3f} → recent {new_ev:+.3f}/"
        f"contract" + (" (decaying)" if new_ev < old_ev - 0.01 else
                       " (holding)" if abs(new_ev - old_ev) <= 0.01 else
                       " (improving)") + ".")

    out = {"generated": int(time.time()), "n_windows": n,
           "calibration": calib,
           "regimes": {"by_dist": by_dist, "by_vol": by_vol, "by_pos": by_pos},
           "insights": insights}
    _write(out)
    return out


def _write(out: dict):
    try:
        DATA_DIR.mkdir(exist_ok=True)
        tmp = INSIGHTS_FILE.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        tmp.replace(INSIGHTS_FILE)
    except Exception:
        pass


if __name__ == "__main__":
    o = analyze()
    print(f"brain: {o['n_windows']} windows")
    for i in o["insights"]:
        print("  -", i)
