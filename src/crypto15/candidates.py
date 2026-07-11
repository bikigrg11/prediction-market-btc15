"""Candidate signals: registry, state machine, and the generator (spec §2–§4).

A *candidate* is a simple, interpretable betting rule over the features we log
for each settled window: at most 3 predicates plus an action (which side to
bet). Candidates are the unit the anti-overfit gate judges. They live in a
four-state machine and only GRADUATED ones may ever place real orders:

    DISCOVERED → SHADOW → GRADUATED → RETIRED
                    └──────── RETIRED (demote, never auto re-promote)

Hard rules (the anti-overfitting discipline):
  * A candidate's rule is immutable. A changed rule is a NEW candidate with a
    fresh creation clock. The registry is append-only for created candidates.
  * created_ts is recorded BEFORE the candidate sees out-of-sample data. Only
    windows that settle AFTER created_ts count toward graduation.
  * Keep rules to <=3 predicates. A 7-feature rule is almost always an overfit
    ghost; complexity is the enemy here.
"""
from __future__ import annotations

import hashlib
import json
import time

from ..config import DATA_DIR

REGISTRY_FILE = DATA_DIR / "candidates.json"

DISCOVERED, SHADOW, GRADUATED, RETIRED = (
    "DISCOVERED", "SHADOW", "GRADUATED", "RETIRED")

# marginal fee rate per $1 contract at price p (the real order fee is
# 0.07*count*p*(1-p) rounded to the cent; per-contract we use it unrounded)
def _fee(p: float) -> float:
    return 0.07 * p * (1.0 - p)


# ---------------------------------------------------------------------------
# window "view": derive the usable features + outcome from a stored record
# ---------------------------------------------------------------------------
def window_view(rec: dict) -> dict | None:
    """Turn a raw windows.jsonl record into a flat view with derived features
    and outcome fields. Returns None if it lacks a usable market price."""
    mp = rec.get("market_p")
    f = rec.get("f") or {}
    if mp is None:
        mp = f.get("market_p")
    if mp is None or rec.get("result") not in ("yes", "no"):
        return None
    mp = min(0.999, max(0.001, float(mp)))
    y = 1 if rec["result"] == "yes" else 0
    fav_side = "yes" if mp >= 0.5 else "no"
    fav_p = mp if mp >= 0.5 else 1.0 - mp
    won_fav = (y == 1) == (mp >= 0.5)
    ret1 = float(f.get("ret1", 0.0) or 0.0)
    vel_agree = 1 if ((fav_side == "yes" and ret1 >= 0) or
                      (fav_side == "no" and ret1 <= 0)) else 0
    dist = f.get("dist_sd", 0.0) or 0.0
    return {
        "ts": rec.get("ts", 0),
        "y": y, "mp": mp,
        "fav_side": fav_side, "fav_p": fav_p, "won_fav": won_fav,
        "abs_dist_sd": abs(float(dist)),
        "vol15": float(f.get("vol15", 0.0) or 0.0),
        "ret1": ret1,
        "ret5": float(f.get("ret5", 0.0) or 0.0),
        "ret15": float(f.get("ret15", 0.0) or 0.0),
        "pos_in_1h": float(f.get("pos_in_1h", 0.5) or 0.5),
        "hourly_trend": float(f.get("hourly_trend", 0.0) or 0.0),
        "vel_agree": vel_agree,
        "hour": rec.get("hour", 0),
        "dow": rec.get("dow", 0),
    }


# ---------------------------------------------------------------------------
# rule evaluation
# ---------------------------------------------------------------------------
def _pred_ok(pred: list, v: dict) -> bool:
    feat, op, val = pred
    x = v.get(feat)
    if x is None:
        return False
    return x >= val if op == "ge" else x <= val


def fires(cand: dict, v: dict) -> bool:
    """True if every predicate holds for this window view."""
    return all(_pred_ok(p, v) for p in cand["rule"])


def net_pnl(cand: dict, v: dict) -> float:
    """Net $ per $1 contract for this candidate's action on this window, held
    to settlement, after the marginal fee. Only meaningful where fires()."""
    action = cand["action"]
    if action == "fav":
        price, win = v["fav_p"], v["won_fav"]
    elif action == "dog":
        price, win = 1.0 - v["fav_p"], not v["won_fav"]
    elif action == "yes":
        price, win = v["mp"], v["y"] == 1
    else:  # "no"
        price, win = 1.0 - v["mp"], v["y"] == 0
    gross = (1.0 - price) if win else -price
    return gross - _fee(price)


def baseline_net_pnl(v: dict) -> float:
    """The 'bet the favorite on every window' baseline the gate compares to."""
    return (1.0 - v["fav_p"] if v["won_fav"] else -v["fav_p"]) - _fee(v["fav_p"])


# ---------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------
def _pctl(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(q * (len(s) - 1))))
    return s[i]


def _rule_sig(action: str, rule: list) -> str:
    body = action + "|" + ";".join(f"{f}{o}{v:.4f}" for f, o, v in sorted(rule))
    return hashlib.sha1(body.encode()).hexdigest()[:12]


def _mk(action: str, rule: list, hypo: str) -> dict:
    return {"action": action, "rule": rule, "hypothesis": hypo,
            "sig": _rule_sig(action, rule)}


def generate(train_views: list[dict]) -> list[dict]:
    """Propose interpretable <=3-predicate candidates. Continuous thresholds are
    drawn from TRAIN percentiles so the rule is defined without seeing the
    out-of-sample data it will be judged on."""
    vol_lo = round(_pctl([v["vol15"] for v in train_views], 0.33), 4)
    vol_hi = round(_pctl([v["vol15"] for v in train_views], 0.66), 4)
    out: list[dict] = []

    fav_grid = [("fav_p", "ge", p) for p in (0.80, 0.85, 0.90)]
    secondary = [
        ("abs_dist_sd", "ge", 0.5), ("abs_dist_sd", "ge", 1.0),
        ("abs_dist_sd", "ge", 1.5),
        ("vol15", "le", vol_lo), ("vol15", "ge", vol_hi),
        ("vel_agree", "ge", 1),
    ]

    # 1-predicate favorite-selection rules
    for fp in fav_grid:
        out.append(_mk("fav", [fp], f"favorite when {fp[0]}>={fp[2]}"))
    for s in secondary:
        out.append(_mk("fav", [s], f"favorite when {s[0]}{s[1]}{s[2]}"))

    # 2-predicate: strong favorite AND a regime/momentum filter
    for fp in fav_grid:
        for s in secondary:
            if s[0] == "fav_p":
                continue
            out.append(_mk("fav", [fp, s],
                           f"favorite when {fp[0]}>={fp[2]} & {s[0]}{s[1]}{s[2]}"))

    # 3-predicate: strong favorite, clear of strike, momentum agrees
    for fp in fav_grid:
        out.append(_mk(
            "fav", [fp, ("abs_dist_sd", "ge", 1.0), ("vel_agree", "ge", 1)],
            f"favorite when {fp[0]}>={fp[2]} & >=1σ clear & momentum agrees"))

    # longshot-reversal (dog) hypothesis: cheap side at an hourly extreme
    out.append(_mk("dog", [("fav_p", "ge", 0.85), ("pos_in_1h", "ge", 0.85)],
                   "fade favorite when price stretched to top of hourly range"))
    out.append(_mk("dog", [("fav_p", "ge", 0.85), ("pos_in_1h", "le", 0.15)],
                   "fade favorite when price stretched to bottom of hourly range"))

    # VOLATILITY-REVERSION (research: Turbine backtest found this the most
    # reliable 15m edge — the market overreacts near coin-flip prices). Held to
    # settlement we test whether a side that just dipped near 0.5 reverts.
    out.append(_mk("yes", [("mp", "ge", 0.40), ("mp", "le", 0.60), ("ret5", "le", 0.0)],
                   "buy YES after a recent dip near coin-flip (vol-reversion up)"))
    out.append(_mk("no", [("mp", "ge", 0.40), ("mp", "le", 0.60), ("ret5", "ge", 0.0)],
                   "buy NO after a recent pop near coin-flip (vol-reversion down)"))
    # position-reversion: BTC stretched to an hourly extreme tends to snap back
    out.append(_mk("yes", [("pos_in_1h", "le", 0.12), ("mp", "le", 0.55)],
                   "buy YES near hourly low (mean-reversion up)"))
    out.append(_mk("no", [("pos_in_1h", "ge", 0.88), ("mp", "ge", 0.45)],
                   "buy NO near hourly high (mean-reversion down)"))
    # momentum continuation near coin-flip: a clear push when the market is
    # still undecided may be underpriced
    out.append(_mk("yes", [("ret5", "ge", 0.10), ("mp", "le", 0.62)],
                   "buy YES on up-momentum while market still near coin-flip"))
    out.append(_mk("no", [("ret5", "le", -0.10), ("mp", "ge", 0.38)],
                   "buy NO on down-momentum while market still near coin-flip"))

    # de-dup by signature
    seen, uniq = set(), []
    for c in out:
        if c["sig"] in seen:
            continue
        seen.add(c["sig"])
        uniq.append(c)
    return uniq


# ---------------------------------------------------------------------------
# registry (append-only for created candidates)
# ---------------------------------------------------------------------------
def load_registry() -> dict:
    try:
        with open(REGISTRY_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {"candidates": {}, "epoch": 0}


def save_registry(reg: dict):
    DATA_DIR.mkdir(exist_ok=True)
    tmp = REGISTRY_FILE.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(reg, f, indent=1)
    tmp.replace(REGISTRY_FILE)


def register_new(reg: dict, proposals: list[dict], created_ts: int) -> int:
    """Add any proposal whose signature isn't already known. Each gets a fresh
    creation clock. Returns how many were newly registered."""
    cands = reg.setdefault("candidates", {})
    known = set(cands.keys())   # candidates are keyed by their rule signature
    n = 0
    for p in proposals:
        if p["sig"] in known:
            continue
        cid = p["sig"]
        cands[cid] = {
            "id": cid, "action": p["action"], "rule": p["rule"],
            "hypothesis": p["hypothesis"], "created_ts": created_ts,
            "state": SHADOW, "stats": {}, "history": [],
            "decay_strikes": 0,
        }
        known.add(p["sig"])
        n += 1
    return n
