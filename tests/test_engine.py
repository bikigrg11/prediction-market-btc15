"""Dependency-free test suite for the crypto15 trading engine.

Run:  ./.venv/bin/python tests/test_engine.py
(pytest is not installed; this is plain assert-based with a tiny runner.)

Covers the critical money-handling logic — fee model, circuit breaker, position
conflicts, balance reconciliation, the candidate gate, and the live view. ANY
new implementation must add cases here and keep the suite green before deploy.
"""
import logging
import os
import sys

logging.disable(logging.CRITICAL)   # quiet the engine's warnings during tests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.crypto15 import engine as E          # noqa: E402
from src.crypto15 import candidates as C      # noqa: E402
from src.crypto15 import gate as G            # noqa: E402
from src.crypto15 import gate_config as GC    # noqa: E402

_passed, _failed = 0, 0


def check(name, cond):
    global _passed, _failed
    if cond:
        _passed += 1
    else:
        _failed += 1
        print(f"  FAIL: {name}")


def approx(a, b, tol=1e-6):
    return abs(a - b) <= tol


# ---------------------------------------------------------------- fee model ---
def test_graduated_price_cap():
    # "worth it" cap: (1-price) >= MIN_WIN_PER_CONTRACT. Currently loosened to
    # 0.04 (price <= 0.96, temporary 2026-06-29; revert to 0.08 if losses rise).
    cap = E.MIN_WIN_PER_CONTRACT
    check("price cap currently 0.02 (<=0.98)", approx(cap, 0.02))
    check("0.98 favorite passes the cap", (1.0 - 0.98) >= cap - 1e-9)
    check("0.99 favorite blocked by cap", (1.0 - 0.99) < cap)


def test_strategy_switches():
    # 2026-07-08: MAX AGGRESSION — all 4 strategies on, caps off (user request)
    check("late_fav ON", E.LATE_FAV_ENABLED is True)
    check("reversion ON", E.REVERSION_EXPERIMENT is True)
    check("model ON", E.MODEL_EXPERIMENT is True)
    check("graduated ON", E.GRAD_EXEC_ENABLED is True)
    check("reversion loss cap OFF", E.REV_LOSS_CAP > 100)
    check("model loss cap OFF", E.MODEL_EXP_LOSS_CAP > 100)
    check("late_fav sigma lowered to 1.0 (max frequency)",
          approx(E.TUNE_DEFAULTS["late_fav_sigma"], 1.0))
    check("hard stop tightened to $4 (~$6 account)", approx(E.HARD_STOP, 4.0))
    check("stops stay OFF (lost money)", E.STOP_ENABLED is False)
    # 2026-07-09 smarter reversion: YES-only, narrowed band
    check("reversion YES-only (NO lost −$26)", E.REV_YES_ONLY is True)
    check("reversion band narrowed to profitable 0.41-0.45",
          approx(E.REV_BAND[0], 0.41) and approx(E.REV_BAND[1], 0.45))


def test_fee():
    # fee = round(0.07 * count * p * (1-p), 2) to NEAREST cent
    check("fee at p=0.5 max", approx(E._fee(0.50, 1), round(0.07 * 0.25, 2)))
    check("fee near 1 ~ 0", E._fee(0.99, 5) <= 0.02)          # tiny near $1
    check("fee near 0 ~ 0", E._fee(0.01, 5) <= 0.02)
    check("fee scales with count", E._fee(0.50, 10) > E._fee(0.50, 1))
    check("fee non-negative", E._fee(0.5, 0) == 0.0)
    # known real-trade value: 0.07*14*0.45*0.55 = 0.2425 -> 0.24
    check("fee rounds to nearest", approx(E._fee(0.45, 14), 0.24))


# ------------------------------------------ reversion overreaction filter ---
def test_rev_overreaction_ok():
    m = E.REV_MOM_MIN
    # buy YES only after a DIP (ret5 negative enough)
    check("YES fires on a dip", E._rev_overreaction_ok("yes", -m - 0.01))
    check("YES blocked on a pop", not E._rev_overreaction_ok("yes", m + 0.01))
    check("YES blocked when flat", not E._rev_overreaction_ok("yes", 0.0))
    # buy NO only after a POP
    check("NO fires on a pop", E._rev_overreaction_ok("no", m + 0.01))
    check("NO blocked on a dip", not E._rev_overreaction_ok("no", -m - 0.01))
    check("unknown side never fires", not E._rev_overreaction_ok("x", 999))


# --------------------------------------------------- position sizing --------
def test_pct_stake():
    check("STAKE_FRACTION is 5%", approx(E.STAKE_FRACTION, 0.05))
    # 5% of $70 = $3.50, above the $3 floor
    check("5% of 70 = 3.5", approx(E._pct_stake(70.0, 1.0), 3.5))
    # tiny bankroll: 5% of $10 = $0.50 -> floored to STAKE_MIN
    check("floors at STAKE_MIN", approx(E._pct_stake(10.0, 1.0), E.STAKE_MIN))
    check("STAKE_MIN is $1", approx(E.STAKE_MIN, 1.0))
    # 5% of $1000 = $50 -> capped at STAKE_MAX
    check("caps at STAKE_MAX", approx(E._pct_stake(1000.0, 1.0), E.STAKE_MAX))
    # confidence multiplier scales it (below the cap): 0.05*100*1.5 = 7.5
    check("mult scales stake", approx(E._pct_stake(100.0, 1.5), 7.5))
    check("STAKE_MAX is $25 (max risk cap)", approx(E.STAKE_MAX, 25.0))
    # grows with the account
    check("grows with account",
          E._pct_stake(400.0, 1.0) > E._pct_stake(100.0, 1.0))
    # a single full-stake loss on a $70 acct is now small (≤ ~$5), not ~$15
    check("max single-trade risk on $70 acct is small",
          E._pct_stake(70.0, 1.5) <= 6.0)
    # adaptive cap: even a winning strategy can't exceed ~10% of balance.
    # 10% frac on $70 with full conf mult = 0.10*70*1.5 = $10.5 (still bounded)
    check("adaptive max stake <= 10% * mult cap",
          E._pct_stake(70.0, 1.5, 0.10) <= 0.10 * 70 * 1.5 + 0.01)
    # a LOSING strategy now floors at FRAC_MIN (5%, user 2026-06-30) — no longer
    # shrinks to 1%. On $70 that's ~$3.50, capped only by STAKE_MAX.
    losing = {"size_hist": {"x": [[-4.0, 4.0]] * 20}}   # ROI -100% -> floor
    check("losing strategy floors at FRAC_MIN (7%)",
          approx(E._adaptive_fraction(losing, "x"), E.FRAC_MIN))


# ---------------------------------------------------- adaptive sizing -------
def test_adaptive_fraction():
    # insufficient data -> FRAC_BASE
    s = {"size_hist": {"g": [[1, 4]] * 3}}
    check("too little data -> FRAC_BASE",
          approx(E._adaptive_fraction(s, "g"), E.FRAC_BASE))
    check("unknown strategy -> FRAC_BASE",
          approx(E._adaptive_fraction({}, "nope"), E.FRAC_BASE))
    # clearly losing recent ROI -> FRAC_MIN (1%)
    losing = {"size_hist": {"g": [[-4.0, 4.0]] * 20}}   # ROI = -100%
    check("losing strategy -> FRAC_MIN",
          approx(E._adaptive_fraction(losing, "g"), E.FRAC_MIN))
    # break-even (ROI 0) -> FRAC_MIN (at/below ROI_LO)
    breakeven = {"size_hist": {"g": [[0.0, 4.0]] * 20}}
    check("break-even -> FRAC_MIN",
          approx(E._adaptive_fraction(breakeven, "g"), E.FRAC_MIN))
    # strongly winning ROI >= ROI_HI -> FRAC_MAX (10%)
    winning = {"size_hist": {"g": [[1.0, 4.0]] * 20}}   # ROI = +25% >> ROI_HI
    check("winning strategy -> FRAC_MAX",
          approx(E._adaptive_fraction(winning, "g"), E.FRAC_MAX))
    # mid ROI -> between min and max
    # ROI exactly halfway: pnl/cost = (ROI_LO+ROI_HI)/2
    midroi = (E.ROI_LO + E.ROI_HI) / 2
    mid = {"size_hist": {"g": [[midroi * 4.0, 4.0]] * 20}}
    f = E._adaptive_fraction(mid, "g")
    check("mid ROI -> between bounds", E.FRAC_MIN < f < E.FRAC_MAX)
    # bounds are 1%..10%
    check("FRAC_MIN is 10% (user 2026-07-08 max risk)", approx(E.FRAC_MIN, 0.10))
    check("FRAC_MAX is 25% (user 2026-07-08 max risk)", approx(E.FRAC_MAX, 0.25))
    check("FRAC_BASE is 10%", approx(E.FRAC_BASE, 0.10))


def test_reset_shrunk_sizing():
    # reset clears strategies whose fraction is BELOW base. With FRAC_MIN==
    # FRAC_BASE (5%) nothing can sit below base, so a loser (at the 5% floor) is
    # NOT reset, and a winner is kept. (The helper still works if a future
    # config sets MIN < BASE.)
    s = {"size_hist": {
        "loser": [[-4.0, 4.0]] * 20,    # ROI -100% -> floored at FRAC_MIN (=base)
        "winner": [[1.0, 4.0]] * 20,    # ROI +25% -> FRAC_MAX -> keep
    }}
    done = E._reset_shrunk_sizing(s)
    check("nothing below base -> nothing reset", done == [])
    check("loser sits at the 5% floor",
          approx(E._adaptive_fraction(s, "loser"), E.FRAC_MIN))
    check("winner at FRAC_MAX kept",
          approx(E._adaptive_fraction(s, "winner"), E.FRAC_MAX))


def test_record_size_hist():
    s = {}
    E._record_size_hist(s, "g", 1.5, 4.0)
    E._record_size_hist(s, "g", -2.0, 3.0)
    check("size_hist records entries", len(s["size_hist"]["g"]) == 2)
    check("size_hist keeps (pnl,cost)", s["size_hist"]["g"][0] == [1.5, 4.0])
    # caps at 100
    for _ in range(150):
        E._record_size_hist(s, "g", 1.0, 4.0)
    check("size_hist capped at 100", len(s["size_hist"]["g"]) == 100)


def test_adaptive_integration_with_stake():
    # a winning strategy sizes bigger than a losing one at the same balance
    winning = {"size_hist": {"late_fav": [[1.0, 4.0]] * 20}, "bankroll": 200.0}
    losing = {"size_hist": {"late_fav": [[-4.0, 4.0]] * 20}, "bankroll": 200.0}
    fw = E._adaptive_fraction(winning, "late_fav")
    fl = E._adaptive_fraction(losing, "late_fav")
    check("winner sizes bigger than loser",
          E._pct_stake(200.0, 1.0, fw) > E._pct_stake(200.0, 1.0, fl))
    check("_grad_stake honors fraction param",
          E._grad_stake(200.0, 1.0, 0.10) > E._grad_stake(200.0, 1.0, 0.01))
    check("_grad_stake ramp shrinks new rule",
          E._grad_stake(200.0, 0.1, 0.05) < E._grad_stake(200.0, 1.0, 0.05))


# ------------------------------------------------------- circuit breaker -----
def _fresh():
    return {"activity": [], "window_count": 0, "breakers": {}}


def test_breaker_streak_resets_on_win():
    s = _fresh()
    E._breaker_record(s, "rev", -2.0)
    E._breaker_record(s, "rev", -2.0)
    check("streak accumulates losses", approx(s["breakers"]["rev"]["running"], -4.0))
    E._breaker_record(s, "rev", +1.0)   # a win
    check("win resets the streak", s["breakers"]["rev"]["running"] == 0.0)
    check("win does not trip", s["breakers"]["rev"]["cooldown_until"] == 0)


def test_breaker_trips_on_consecutive_losses():
    s = _fresh()
    s["window_count"] = 100
    E._breaker_record(s, "rev", -2.99)
    check("not benched after 1 loss", not E._breaker_blocked(s, "rev"))
    E._breaker_record(s, "rev", -2.92)   # cumulative -5.91 <= -5
    check("benched after 2nd consecutive loss", E._breaker_blocked(s, "rev"))
    check("cooldown set to window_count + COOLDOWN",
          s["breakers"]["rev"]["cooldown_until"] == 100 + E.BREAKER_COOLDOWN)
    check("trip counted", s["breakers"]["rev"]["trips"] == 1)
    check("streak reset after trip", s["breakers"]["rev"]["running"] == 0.0)


def test_breaker_cooldown_expires():
    s = _fresh()
    s["window_count"] = 10
    E._breaker_record(s, "rev", -6.0)            # trip -> cooldown_until 15
    check("blocked during cooldown", E._breaker_blocked(s, "rev"))
    s["window_count"] = 14
    check("still blocked at window 14", E._breaker_blocked(s, "rev"))
    s["window_count"] = 15
    check("unblocked at window 15", not E._breaker_blocked(s, "rev"))


def test_breaker_buffer_does_not_absorb_streak():
    """The exact bug the user caught: an earlier profit must NOT prevent benching
    on a fresh losing streak."""
    s = _fresh()
    s["window_count"] = 5
    E._breaker_record(s, "rev", +10.0)           # big earlier win
    E._breaker_record(s, "rev", -2.99)
    E._breaker_record(s, "rev", -2.92)           # streak -5.91
    check("benches despite prior profit buffer", E._breaker_blocked(s, "rev"))


def test_breaker_independent_per_strategy():
    s = _fresh()
    s["window_count"] = 1
    E._breaker_record(s, "rev", -6.0)
    check("rev benched", E._breaker_blocked(s, "rev"))
    check("late_fav NOT benched", not E._breaker_blocked(s, "late_fav"))


# --------------------------------------------------------- _conflicts --------
def test_conflicts():
    check("empty window: any side ok", not E._conflicts({}, "yes"))
    check("same side YES on YES ok (stack)",
          not E._conflicts({"late_side": "yes"}, "yes"))
    check("opposite NO on YES blocked",
          E._conflicts({"late_side": "yes"}, "no"))
    check("opposite YES on NO blocked",
          E._conflicts({"rev_side": "no"}, "yes"))
    check("same side across two strats ok",
          not E._conflicts({"grad_side": "yes", "rev_side": "yes"}, "yes"))
    check("any opposite among several blocks",
          E._conflicts({"grad_side": "yes", "rev_side": "yes"}, "no"))
    check("None side ignored", not E._conflicts({"late_side": None}, "no"))


# ------------------------------------------------ open-position cost ---------
def test_open_position_cost():
    s = {"windows": {
        "a": {"late_side": "yes", "late_cost": 5.0, "settled": False},
        "b": {"rev_side": "no", "rev_cost": 3.0, "settled": False},
        "c": {"grad_side": "yes", "grad_cost": 4.0, "settled": True},   # settled
        "d": {"settled": False},                                        # no pos
    }}
    # open = a(5) + b(3); c is settled, d has none
    check("open cost sums unsettled positions",
          approx(E._open_position_cost(s), 8.0))


# ------------------------------------------- cash reconciliation ------------
def _recon_state(pnl=0.0, anchor=None, windows=None):
    s = {"activity": [], "pilot": {"pnl": pnl}, "windows": windows or {}}
    if anchor is not None:
        s["cash_anchor"] = anchor
    return s


def test_reconcile_calibrates_first_call():
    s = _recon_state(pnl=0.0)
    d = E._reconcile_cash(s, 100.0)
    check("first call returns None (calibrating)", d is None)
    check("anchor set on first call", approx(s["cash_anchor"], 100.0))


def test_reconcile_clean_when_pnl_matches_cash():
    s = _recon_state(pnl=0.0)
    E._reconcile_cash(s, 100.0)            # anchor 100
    s["pilot"]["pnl"] = 1.0                # won $1
    d = E._reconcile_cash(s, 101.0)        # cash up $1 -> clean
    check("clean settlement drift ~0", approx(d, 0.0))
    check("pnl unchanged when clean", approx(s["pilot"]["pnl"], 1.0))


def test_reconcile_deposit_flagged_not_counted():
    s = _recon_state(pnl=1.0, anchor=100.0)
    d = E._reconcile_cash(s, 131.0)        # +$30 vs expected 101
    check("deposit drift detected", approx(d, 30.0))
    check("deposit NOT folded into pnl", approx(s["pilot"]["pnl"], 1.0))
    check("anchor re-anchored to reality", approx(s["cash_anchor"], 130.0))


def test_reconcile_fee_rounding_folded():
    s = _recon_state(pnl=1.0, anchor=100.0)
    d = E._reconcile_cash(s, 100.97)       # -$0.03 vs expected 101
    check("fee-rounding drift", approx(d, -0.03))
    check("fee-rounding folded into pnl", approx(s["pilot"]["pnl"], 0.97))


def test_reconcile_accounts_for_open_positions():
    s = _recon_state(pnl=0.0, anchor=100.0, windows={
        "w": {"late_side": "yes", "late_cost": 5.0, "settled": False}})
    d = E._reconcile_cash(s, 95.0)         # expected = 100 + 0 - 5 = 95
    check("open position cost accounted -> clean", approx(d, 0.0))


def test_reconcile_none_cash():
    check("None cash returns None", E._reconcile_cash(_recon_state(), None) is None)


def test_bankroll_cached():
    check("uses cached bankroll",
          approx(E._bankroll_cached({"bankroll": 88.0}), 88.0))
    check("falls back when missing", E._bankroll_cached({}) > 0)


# ----------------------------------------------- max drawdown ---------------
def test_max_drawdown():
    md, cd = E._max_drawdown([])
    check("empty series -> 0,0", md == 0.0 and cd == 0.0)
    md, cd = E._max_drawdown([1, 2, 3, 4])
    check("monotonic up -> 0 dd", md == 0.0)
    check("monotonic up -> 0 current dd", cd == 0.0)
    md, cd = E._max_drawdown([0, -1, -2, -3])
    check("monotonic down -> full dd", approx(md, 3.0))
    check("monotonic down -> current dd = full", approx(cd, 3.0))
    # V shape: peak 10, trough 2, recover to 7
    md, cd = E._max_drawdown([10, 6, 2, 5, 7])
    check("V-shape max dd = 8", approx(md, 8.0))
    check("V-shape current dd from peak = 3", approx(cd, 3.0))
    # the user's real numbers: peak +58.08 -> trough -117.09
    md, _ = E._max_drawdown([58.08, 0, -117.09])
    check("matches reported lifetime DD", approx(md, 175.17))
    # W shape: two troughs, deeper second one is the max
    md, cd = E._max_drawdown([10, 5, 8, 1, 4])
    check("W-shape takes deepest trough", approx(md, 9.0))


def test_risk_outcome():
    from src.crypto15 import ui
    # no pilot -> falls back to pnl_series[-1]
    s = {"pnl_series": [0, 10, 4, 12], "trades": [
        {"pnl": 1, "live": True, "ts": 0}, {"pnl": -1, "live": True, "ts": 0}]}
    r = ui._risk_outcome(s)
    check("risk peak", approx(r["peak"], 12.0))
    check("risk pnl = last point (no pilot)", approx(r["pnl"], 12.0))
    check("risk max_dd = 6 (10->4)", approx(r["max_dd"], 6.0))
    check("risk current dd 0 (at new peak)", approx(r["cur_dd"], 0.0))
    check("risk win rate", approx(r["win_rate"], 0.5))
    check("risk handles empty", ui._risk_outcome({})["max_dd"] == 0.0)


def test_risk_outcome_uses_reconciled_pnl():
    from src.crypto15 import ui
    # pilot.pnl (reconciled to real cash) must win over the raw pnl_series tail —
    # this is the bug where the two "lifetime P&L" cards disagreed.
    s = {"pnl_series": [0, 10, 4, 12], "pilot": {"pnl": 8.0}, "trades": []}
    r = ui._risk_outcome(s)
    check("lifetime P&L == reconciled pilot.pnl", approx(r["pnl"], 8.0))
    # curve offset by (8-12)=-4 -> [-4,6,0,8]: peak 8, max_dd 6, current dd 0
    check("peak on aligned curve", approx(r["peak"], 8.0))
    check("max_dd on aligned curve", approx(r["max_dd"], 6.0))
    check("current dd 0 at end-peak", approx(r["cur_dd"], 0.0))


# ------------------------------------------ dashboard sizing snapshot --------
def test_open_trades():
    from src.crypto15 import ui
    s = {"windows": {
        "KXBTC15M-26JUL09-A": {"late_side": "yes", "late_count": 3,
                               "late_cost": 2.6, "settled": False},
        "KXBTC15M-26JUL09-B": {"grad_side": "no", "grad_count": 4,
                               "grad_cost": 3.6, "settled": False},
        "KXBTC15M-26JUL09-C": {"late_side": "yes", "late_count": 2,
                               "late_cost": 1.8, "settled": True},   # settled
        "KXBTC15M-26JUL09-D": {"settled": False},                    # no position
    }}
    ot = ui._open_trades(s)
    check("open trades excludes settled + empty", len(ot) == 2)
    strats = {t["strat"] for t in ot}
    check("shows held late_fav", "late_fav" in strats)
    check("shows held graduated", "graduated" in strats)
    check("entry price = cost/count", approx(
        [t for t in ot if t["strat"] == "late_fav"][0]["price"],
        round(2.6 / 3, 2)))
    check("no open positions -> empty", ui._open_trades({"windows": {}}) == [])


def test_sizing_snapshot_matches_engine():
    from src.crypto15 import ui
    st = {"size_hist": {
        "late_fav": [[1.0, 4.0]] * 20,     # winning -> high frac
        "reversion": [[-4.0, 4.0]] * 20,   # losing -> 1%
        "model": [[1.0, 4.0]] * 3,         # warming up -> base
    }}
    snap = {x["strat"]: x for x in ui._sizing_snapshot(st)}
    check("snapshot covers 4 strategies", len(snap) == 4)
    for strat in ("late_fav", "reversion", "model", "graduated"):
        check(f"dashboard frac == engine for {strat}",
              approx(snap[strat]["frac"], E._adaptive_fraction(st, strat)))


# --------------------------------------------------- candidate logic --------
def test_candidate_view_and_fires():
    rec = {"ts": 1, "result": "yes", "market_p": 0.9, "hour": 3, "dow": 2,
           "f": {"dist_sd": 1.8, "vol15": 0.01, "ret1": 0.1, "ret5": 0.0,
                 "pos_in_1h": 0.6}}
    v = C.window_view(rec)
    check("view fav_side from mp", v["fav_side"] == "yes")
    check("view fav_p", approx(v["fav_p"], 0.9))
    check("view abs_dist_sd", approx(v["abs_dist_sd"], 1.8))
    cand = {"action": "fav", "rule": [["abs_dist_sd", "ge", 1.5]]}
    check("fires at 1.8 sigma", C.fires(cand, v))
    v_lo = dict(v, abs_dist_sd=0.9)
    check("does not fire at 0.9 sigma", not C.fires(cand, v_lo))


def test_candidate_net_pnl_after_fee():
    # favorite YES @ 0.9 wins -> gross (1-0.9)=0.10, minus fee
    v = {"fav_side": "yes", "fav_p": 0.9, "won_fav": True, "mp": 0.9, "y": 1}
    cand = {"action": "fav"}
    expect = (1 - 0.9) - 0.07 * 0.9 * 0.1
    check("net_pnl favorite win after fee", approx(C.net_pnl(cand, v), expect))
    v_lose = dict(v, won_fav=False, y=0)
    check("net_pnl favorite loss", C.net_pnl(cand, v_lose) < 0)


def test_window_view_rejects_bad_records():
    check("no market_p -> None", C.window_view({"result": "yes"}) is None)
    check("no result -> None", C.window_view({"market_p": 0.5}) is None)


# -------------------------------------------- the gate (anti-overfit) -------
def test_gate_efficient_market_graduates_nothing():
    """On a synthetic EFFICIENT market (favorite wins exactly at its price), no
    candidate should graduate — the core statistical guarantee."""
    import random
    random.seed(7)
    recs = []
    for i in range(700):
        mp = random.uniform(0.35, 0.95)
        y = 1 if random.random() < mp else 0
        recs.append({"ts": 1000 + i, "result": "yes" if y else "no",
                     "market_p": mp, "hour": i % 24, "dow": i % 7,
                     "f": {"dist_sd": random.uniform(-2, 2),
                           "vol15": random.uniform(0.005, 0.03),
                           "ret1": random.uniform(-1, 1),
                           "ret5": random.uniform(-1, 1),
                           "ret15": random.uniform(-2, 2),
                           "pos_in_1h": random.random()}})
    views = [v for v in (C.window_view(r) for r in recs) if v]
    reg = {"candidates": {}, "epoch": 0}
    C.register_new(reg, C.generate(views[:420]), created_ts=views[420]["ts"])
    summary = G.run_gate(reg, views)
    check("efficient market -> 0 graduated", summary["graduated_total"] == 0)


def test_bh_correction_monotonic():
    # Benjamini-Hochberg: with all tiny p-values everything passes; with all
    # large p-values nothing passes.
    allp = {f"c{i}": 0.0001 for i in range(10)}
    check("BH passes all when p tiny", len(G.benjamini_hochberg(allp, 0.05)) == 10)
    bigp = {f"c{i}": 0.9 for i in range(10)}
    check("BH passes none when p large", len(G.benjamini_hochberg(bigp, 0.05)) == 0)


# ----------------------------------------------------------- runner ---------
def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        try:
            t()
        except Exception as e:
            global _failed
            _failed += 1
            print(f"  ERROR in {t.__name__}: {e}")
    total = _passed + _failed
    print(f"\n{_passed}/{total} checks passed"
          + ("" if not _failed else f"  ({_failed} FAILED)"))
    sys.exit(1 if _failed else 0)


if __name__ == "__main__":
    main()
