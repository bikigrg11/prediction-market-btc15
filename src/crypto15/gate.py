"""The anti-overfit gate (spec §5) — the part that makes the search not a money
incinerator. Four independent checks; a SHADOW candidate must pass ALL FOUR to
graduate, and a GRADUATED candidate is retired the moment its edge decays:

  1. OUT-OF-SAMPLE ONLY     — only windows settling after the candidate's
                              creation clock count. In-sample is ignored.
  2. FEE-AWARE NET EDGE     — net $/contract after fee must clear a bar AND beat
                              the 'bet the favorite blindly' baseline.
  3. MULTIPLE-TESTING corr. — Benjamini-Hochberg FDR (or Bonferroni) across all
                              candidates scored this epoch. Defends against the
                              507-window 'looked good by chance' failure.
  4. STABILITY              — edge positive in >= K of N time blocks, not one
                              lucky streak.

All thresholds come from gate_config. No real money moves here — this only sets
candidate states.
"""
from __future__ import annotations

import math
import random
import time

from . import candidates as C
from . import gate_config as G


# --- small pure-python stats ----------------------------------------------
def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs):
    n = len(xs)
    if n < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def _phi(z):
    """Standard normal CDF via erf."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def p_value_normal(diffs) -> float:
    """One-sided p-value for H1: mean(diffs) > 0 via the normal approximation."""
    n = len(diffs)
    sd = _std(diffs)
    if n < 2 or sd == 0:
        return 1.0
    t = _mean(diffs) / (sd / math.sqrt(n))
    return 1.0 - _phi(t)


def p_value_bootstrap(diffs, n_boot: int = None) -> float:
    """One-sided p-value via the bootstrap: resample the paired differences with
    replacement and measure how often the resampled mean is <= 0. Robust to the
    skewed, heavy-tailed P&L of binary contracts (a handful of full $1 wins or
    losses dominate the variance, breaking the normal approximation)."""
    n = len(diffs)
    if n < 2:
        return 1.0
    if _std(diffs) == 0:
        return 0.0 if _mean(diffs) > 0 else 1.0
    nb = n_boot or G.BOOTSTRAP_N
    rng = random.Random(1234567)   # fixed seed -> reproducible gate decisions
    le0 = 0
    for _ in range(nb):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        if s <= 0:
            le0 += 1
    return le0 / nb


def p_value_gt0(diffs) -> float:
    """Significance of mean(diffs) > 0, bootstrap or normal per config."""
    return (p_value_bootstrap(diffs) if G.USE_BOOTSTRAP
            else p_value_normal(diffs))


def benjamini_hochberg(pvals: dict, q: float) -> set:
    """Return the set of ids whose p-value passes BH false-discovery control."""
    if not pvals:
        return set()
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    passed, kmax = set(), 0
    for i, (_id, p) in enumerate(items, start=1):
        if p <= (i / m) * q:
            kmax = i
    for i, (_id, _p) in enumerate(items, start=1):
        if i <= kmax:
            passed.add(_id)
    return passed


# --- per-candidate evaluation ---------------------------------------------
def evaluate(cand: dict, all_views: list) -> dict:
    """Score one candidate on its out-of-sample window set. Returns a metrics
    dict; does not mutate the candidate."""
    created = cand.get("created_ts", 0)
    oos = [v for v in all_views if v["ts"] > created]
    fired = [v for v in oos if C.fires(cand, v)]
    n = len(fired)
    m = {"n_oos": len(oos), "n_fired": n, "eligible": n >= G.MIN_OOS_WINDOWS}
    if not oos:
        m.update(mean_pnl=0.0, edge=0.0, pval=1.0, stable_blocks=0)
        return m
    base_mean = _mean([C.baseline_net_pnl(v) for v in oos])
    if n == 0:
        m.update(mean_pnl=0.0, edge=-base_mean, pval=1.0, stable_blocks=0,
                 base_mean=base_mean)
        return m
    pnls = [C.net_pnl(cand, v) for v in fired]
    diffs = [p - base_mean for p in pnls]
    # stability: split time-ordered fired windows into blocks
    blocks_pos = 0
    if n >= G.N_STABLE_BLOCKS:
        sz = n // G.N_STABLE_BLOCKS
        for b in range(G.N_STABLE_BLOCKS):
            seg = diffs[b * sz:(b + 1) * sz] if b < G.N_STABLE_BLOCKS - 1 else diffs[b * sz:]
            if _mean(seg) > 0:
                blocks_pos += 1
    m.update(
        mean_pnl=round(_mean(pnls), 5),
        base_mean=round(base_mean, 5),
        edge=round(_mean(diffs), 5),
        pval=round(p_value_gt0(diffs), 5),
        stable_blocks=blocks_pos,
    )
    return m


def _decayed(cand: dict, all_views: list) -> bool:
    """A graduated candidate whose last DECAY_WINDOWS fired windows no longer
    clear the edge bar — retire it (continuous re-proof, spec §6)."""
    created = cand.get("created_ts", 0)
    fired = [v for v in all_views if v["ts"] > created and C.fires(cand, v)]
    if len(fired) < G.DECAY_WINDOWS:
        return False
    recent = fired[-G.DECAY_WINDOWS:]
    base_mean = _mean([C.baseline_net_pnl(v) for v in all_views if v["ts"] > created])
    edge = _mean([C.net_pnl(cand, v) - base_mean for v in recent])
    return edge < G.MIN_NET_EDGE_PER_WINDOW


# --- the gate over the whole registry -------------------------------------
def run_gate(reg: dict, all_views: list) -> dict:
    """Evaluate every SHADOW/GRADUATED candidate, apply multiple-testing
    correction, and update states. Returns a summary of what changed."""
    cands = reg.get("candidates", {})
    metrics = {}
    # checks 1,2,4 first; collect p-values of eligible+edge-positive candidates
    pvals = {}
    for cid, cand in cands.items():
        if cand["state"] not in (C.SHADOW, C.GRADUATED):
            continue
        m = evaluate(cand, all_views)
        metrics[cid] = m
        cand["stats"] = m
        if (m["eligible"]
                and m.get("mean_pnl", -1) >= G.MIN_NET_EDGE_PER_WINDOW
                and m.get("edge", -1) >= G.MIN_NET_EDGE_PER_WINDOW
                and m.get("stable_blocks", 0) >= G.MIN_STABLE_BLOCKS):
            pvals[cid] = m["pval"]

    # check 3: multiple-testing correction across the survivors of 1,2,4
    if G.USE_FDR:
        sig = benjamini_hochberg(pvals, G.FDR_Q)
    else:
        thresh = G.BONFERRONI_ALPHA / max(1, len(pvals))
        sig = {cid for cid, p in pvals.items() if p <= thresh}

    promoted, retired = [], []
    for cid, cand in cands.items():
        if cand["state"] == C.SHADOW and cid in sig:
            cand["state"] = C.GRADUATED
            cand["graduated_ts"] = int(time.time())
            promoted.append(cid)
        elif cand["state"] == C.GRADUATED and _decayed(cand, all_views):
            cand["state"] = C.RETIRED
            cand["retired_ts"] = int(time.time())
            retired.append(cid)

    reg["epoch"] = reg.get("epoch", 0) + 1
    return {
        "epoch": reg["epoch"],
        "n_candidates": len(cands),
        "n_eligible": sum(1 for m in metrics.values() if m["eligible"]),
        "n_passed_123": len(pvals),
        "n_significant": len(sig),
        "promoted": promoted,
        "retired": retired,
        "graduated_total": sum(1 for c in cands.values() if c["state"] == C.GRADUATED),
        "metrics": metrics,
    }
