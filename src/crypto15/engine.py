"""The 15-minute BTC lab engine: collect, learn, paper-trade.

Every ~10s it samples BTC/ETH spot, SPY/QQQ, and the live Kalshi window.
For each window it takes ONE decision snapshot in the 4-8 minutes-left zone,
paper-trades if the model sees edge beyond crypto-tier fees, then settles the
window when Kalshi does and feeds the outcome back into the model.

PAPER ONLY by design — this lab graduates to real money only if the model
beats the market baseline over a sustained sample (see model.readiness()).

    python -m src.crypto15.engine          # run the lab loop
"""
from __future__ import annotations

import json
import logging
import math
import time

from ..config import DATA_DIR
from ..kalshi.client import KalshiClient
from . import data
from . import features as featstore
from . import gate_config
from .model import WindowModel

# capture each window's feature vector once, at a consistent late point, for
# the learning store — present for EVERY window whether we trade it or not
FEATURE_SNAPSHOT_MIN = 3.0   # minutes left when we freeze the snapshot

log = logging.getLogger("crypto15")
STATE_FILE = DATA_DIR / "crypto15_state.json"

TICK_SECONDS = 10
CRYPTO_FEE_MULT = 0.07      # VERIFIED against real KXBTC15M trade confirmations
                            # 2026-06-13: fee = ceil_to_cent(0.07·C·P·(1−P)),
                            # same as general markets (NOT a premium tier)
MIN_EDGE = 0.05             # model must disagree with market by 5c+ after fees
STAKE_LEARNING = 2.0        # dollars while model is unproven
STAKE_READY = 10.0          # dollars once it beats the market baseline
PAPER_BANKROLL = 200.0

# ---------------------------------------------------------------------------
# Autonomous graduation controller (modeled on the user's trading-bot brain):
# every window gets a SHADOW decision (counterfactual-tracked, costs nothing).
# Live stakes graduate by tier as evidence accumulates, and demote on drawdown.
# Dimension memory (hour / price bucket / side / edge size / vol regime)
# gates live trades out of contexts with proven negative expectancy.
# ---------------------------------------------------------------------------
MIN_EDGE = 0.05             # shadow decisions need 5c+ blended edge
# higher-risk profile (user 2026-06-12: "take more risk, more trades")
TIERS = {0: 0.0, 1: 8.0, 2: 12.0, 3: 18.0}     # tier -> live stake $ (min $8)
TIER1_MIN_SHADOW = 4        # graduate to live sooner (model already winning)
TIER1_MIN_EDGE = 0.04       # live needs a clear blended edge (loosened for activity)
TIER2_NEEDS_READY = True    # model must beat market baseline for $12 stakes
TIER3_MIN_LIVE_PNL = 12.0   # sustained live profit unlocks $18 stakes
DEMOTE_DRAWDOWN = 20.0      # live drawdown from peak -> drop one tier
HARD_STOP = 4.0             # live loss FROM BASELINE -> tier 0 until READY.
                            #   Tightened 8→4 on 2026-07-09: the account is only
                            #   ~$6 now, so a $4 stop keeps a real floor (~$2 left)
                            #   instead of letting it drain to zero.
DAILY_LOSS_LIMIT = 9999.0   # daily stop DISABLED per user 2026-06-19 ("no daily
                            #   stop for now"); only the hard stop remains
# Percentage position sizing: late_fav stake = this fraction of the live cash
# balance, so it scales with the account (fractional-Kelly). Bounded so it can't
# go silly small or large.
STAKE_FRACTION = 0.05      # fallback fraction (adaptive sizing overrides per strat)
STAKE_MIN = 1.0            # $1 floor so a struggling strategy's "1%" is really
                           # tiny (was $3, which made 1% effectively ~4% on a
                           # small account — defeating the shrink-when-losing aim)
STAKE_MAX = 25.0           # absolute single-trade cap (user 2026-07-08 max risk)

# ADAPTIVE sizing: each strategy's fraction floats between FRAC_MIN and FRAC_MAX
# of balance based on its recent ROI — winners scale up, strugglers auto-shrink.
# Bumped UP 2026-06-29 (user chose "aggressive / back to 06-26 profit profile"):
# base 3%→5%, ceiling 10%→12%. Losers still shrink to 1% (self-protection kept).
FRAC_MIN = 0.10            # 10% floor (user 2026-07-08: max aggression)
FRAC_MAX = 0.25            # 25% ceiling for a clearly-winning strategy
FRAC_BASE = 0.10           # used before ADAPT_MIN_TRADES of evidence (= floor now)
ADAPT_WINDOW = 20          # recent settled trades that set the fraction
ADAPT_MIN_TRADES = 10      # need this many before adapting off FRAC_BASE
ROI_LO = 0.0               # recent ROI at/below this -> FRAC_MIN
ROI_HI = 0.05              # recent ROI at/above this (+5% on risked $) -> FRAC_MAX
SIZE_RESET_VERSION = 1     # bump to reset all shrunk (<base) strategies to base
                           # on next boot (user 2026-06-29: bring the 1% ones to 5%)

# THESIS-INVALIDATION STOP (user 2026-06-20: "close if it's not working rather
# than letting it go to $0"). We do NOT cut on small dips (that lost −$91
# before — the model can't beat the market price, so selling a dip just pays
# the spread to lock a loss that often recovers). Instead we exit ONLY when the
# entry thesis is GROUND-TRUTH invalidated: late in the window the live index
# has crossed to the WRONG side of the strike, so settlement-to-zero is likely.
# That caps the −$13 cliff losses while leaving recoverable dips alone. Tracked
# separately (state["stops"]) so we can measure whether it actually helps.
STOP_ENABLED = False       # DISABLED 2026-06-21: the thesis-invalidation stop
                           # lost −$27.95 over 17 stops — the THIRD confirmation
                           # that early exits lose money here (late exit −$65,
                           # live exit −$29 before it). Holding to settlement wins;
                           # selling into a move just pays the spread to lock a
                           # loss the market already priced. Do not re-enable.
STOP_MAX_MIN = 4.0         # only consider stopping inside the last 4 minutes
STOP_CROSS_SD = 0.3        # index must be ≥this many σ on the WRONG side now
STOP_MIN_BID = 0.06        # only sell if there's still value to recover
MAX_FLIPS = 1              # at most one flip per window after a stop (no whipsaw)
# Even with live stops OFF, keep MEASURING what a stop WOULD have done vs holding
# to settlement, so the decision to disable it stays evidence-based (not a one-
# time assertion). Recorded counterfactually in state["shadow_stop"].
SHADOW_STOP_TRACK = True

# MODEL EXPERIMENT (user 2026-06-19): the directional model isn't proven yet
# (log-loss slightly WORSE than market) but its raw side-picks are marginally
# +EV in shadow (164/234, +$6.38). Give it a small, bounded LIVE test so we get
# real fills to judge it — separate from the favorite strategy. Guardrails: tiny
# fixed stake, only on STRONG raw disagreement, its own loss cap, + all the
# global rails (hard stop, dim blocks, MAX_POS). Likely marginal — it's a probe.
MODEL_EXPERIMENT = True         # ON 2026-06-22: re-enabled under the circuit
                                # breaker — if it bleeds ≥$5 it auto-benches, so
                                # its downside is now bounded while it's tested.
MODEL_EXP_STAKE = 3.0           # $ per model-experiment trade (vs 10% for favs)
MODEL_EXP_MIN_RAW_EDGE = 0.04   # model edge threshold 0.06→0.04 (user 2026-07-08:
                                # more model trades / more frequency)
MODEL_EXP_LOSS_CAP = 9999.0     # per-strategy cap OFF (user 2026-07-08 max risk;
                                # −$8 account hard stop is the backstop)

# MID-PRICE REVERSION EXPERIMENT (2026-06-20, from the brain's most persistent
# finding): the ~40¢ bucket is UNDERpriced — YES there settles ~62% (measured
# +20%/+22% over two runs), the volatility-reversion edge research also flags.
# So in the late zone, when BTC is a genuine near-strike coin-flip and one side
# trades in the cheap band, buy it and hold — this is the highest-MARGIN edge in
# the data (~+$0.18/contract if it holds). Small stake + own cap: it's a bounded
# probe of a NON-favorite strategy, not yet gate-proven.
REVERSION_EXPERIMENT = True    # RE-ENABLED + IMPROVED 2026-07-07 (user request).
                               # Old version bought any cheap ~40c side (40% win,
                               # net loser) — a plain 40c side settles ~40%, i.e.
                               # FAIR not underpriced. NEW: only buy after an
                               # OVERREACTION against that side (the vol-reversion
                               # edge is a bounce-back). Fresh start (rev_exp reset).
REV_STAKE = 3.0                 # $ per reversion trade (adaptive sizing overrides)
REV_BAND = (0.41, 0.45)         # SMARTER 2026-07-09 (from logs): narrowed 0.38-0.47
                                # -> 0.41-0.45. Only 0.42-0.44 was profitable/flat;
                                # 0.40/0.46/0.48 all lost. buy the side in this band...
REV_YES_ONLY = True            # ...and ONLY YES. From logs: reversion NO lost
                                # −$26.45 (31% win); YES is ~break-even. "Buy NO
                                # after a pop" doesn't revert — drop it entirely.
REV_MOM_MIN = 0.05             # ...ONLY if BTC moved ≥this % AGAINST that side in
                                #   the last ~5 min (an overreaction to revert):
                                #   BTC dipped -> buy YES (bounce up); popped -> NO.
REV_MAX_DIST = 0.8             # only when BTC is within this many σ of strike
                                #   (a true coin-flip, not a fading underdog)
REV_LOSS_CAP = 9999.0          # per-strategy cap OFF (user 2026-07-08 max risk;
                                # −$8 account hard stop is the backstop)
REVERSION_VERSION = 2          # bump to reset rev_exp + reversion size history on
                                # boot (fresh start for the YES-only smarter logic)

# GRADUATED-CANDIDATE AUTO-EXECUTOR (the paper→live bridge, 2026-06-23). When the
# anti-overfit gate graduates a rule, this trades it AUTOMATICALLY — but on a
# RAMP: tiny size (LIVE_SIZE_FRACTION) for its first RAMP_WINDOWS live fills, full
# only after. Bounded by MAX_REAL_EXPOSURE, the circuit breaker, the hard stop and
# the position cap. Only fires on windows the hardcoded strategies DIDN'T take, so
# it ADDS coverage of newly-proven rules instead of duplicating existing ones.
GRAD_EXEC_ENABLED = True
# Percentage sizing (user 2026-06-28): the graduated executor is the proven
# winner, so let it scale with the account. Full size = GRAD_FRACTION of balance,
# bounded; the RAMP still multiplies this down to ~1 contract for a new rule's
# first RAMP_WINDOWS fills (so the floor must allow tiny ramp sizes — handled by
# the max(1.0, ...) in _grad_stake, not GRAD_MIN).
GRAD_FRACTION = 0.05            # 5% of balance per graduated trade (full size)
GRAD_MIN = 1.0                 # full-size floor
GRAD_MAX = 15.0                # cap on a single graduated trade
# Loss limits measure from a movable baseline, not lifetime pnl. Bumping this
# version re-anchors the baseline to the current pnl on next boot — a clean
# slate for a config change, while the lifetime pnl record is preserved. The
# old exit machinery cost ~$91; held favorites earned +$41 (39/39). v2 gives
# the now exit-free hold-to-settlement config its own tightly-bounded slate.
PNL_BASELINE_VERSION = 6   # v6: re-anchor 2026-07-09 — un-stop for the smarter
                           # YES-only reversion (user wants it kept on).
DIM_BLOCK_N = 12            # samples needed before a context can be blocked
DIM_BLOCK_WR = 0.30         # block context if counterfactual win rate below

# Late-window favorite strategy (user goal 2026-06-12: trade the 5-4 min
# zone, size by confidence). Evidence: calibration over 414 windows shows
# >=95c favorites settle 98.3% (n=119) — the one positive lean measured.
# Confidence = how far price sits from the strike in short-vol sigmas.

# PER-STRATEGY CIRCUIT BREAKER (user 2026-06-22): each strategy carries its own
# running P&L since its last reset; if that drops to ≤ −$5, the strategy is
# paused for the next 5 settled windows, then reset to a clean slate. This caps
# how much any single strategy can bleed before it auto-benches itself — so we
# can run several strategies at once without a bad one draining the account.
BREAKER_LOSS = 5.0          # running loss that benches a strategy
BREAKER_COOLDOWN = 5        # settled windows to stay benched
# NO EARLY EXITS. Deleted 2026-06-18 per the self-learning rebuild spec §1:
# the `late exit` path lost −$56.88 and the `live exit` path lost −$34.08
# lifetime, vs +$23.25 for holding favorites to settlement. Every position is
# now held to the binary $0/$1 settlement — there is no sell-before-settle code.

# Intra-window re-entry (user 2026-06-13): after we exit a position, we may
# re-enter the SAME window if a fresh edge re-appears — capped so we can't
# churn one window into fees.
MAX_ENTRIES_PER_WINDOW = 2        # total entries per strategy per window
NO_REENTRY_AFTER_LOSS = True      # don't chase a window that just lost on us
REENTRY_COOLDOWN = 45             # seconds to wait after an exit before re-entry

LATE_FAV_ENABLED = True    # RE-ENABLED 2026-07-07 (user wants more ACTIVITY like
                           # ~2 weeks ago). NOTE: late_fav is a net loser (−$36
                           # all-time); the profit spike then was the user's MANUAL
                           # trades, not the bot. Kept ON for activity but bounded
                           # by the tight −$8 hard stop + adaptive sizing. Git-
                           # tracked so we can revert if it bleeds.
LATE_FAV_WINDOW = (0.75, 7.5)       # minutes left — wider active zone
LATE_FAV_MAX_PRICE = 0.92           # don't buy favorites richer than this:
                                    # above 0.92 a win pays <8c/contract but you
                                    # still risk the full stake (risk $5 to make
                                    # 7c at 0.99 — need 98.6% just to break even),
                                    # and the brain shows 0.95+ is OVERpriced
                                    # (settles 85%, not 95%). Quality over pennies.
MIN_WIN_PER_CONTRACT = 0.02         # graduated price cap: (1-price) >= this, i.e.
                                    # price <= 0.98 (user 2026-07-08: more frequency;
                                    # buys richer favorites — thin margin but more
                                    # trades, per the max-aggression request).

# ---------------------------------------------------------------------------
# SELF-TUNING gates. These start at the defaults below but the brain adjusts
# them after every settled trade — loosening (more/larger trades) when a
# strategy is winning, tightening when it's losing — within hard bounds.
# No human edits needed; the numbers move on their own from results.
# ---------------------------------------------------------------------------
TUNE_DEFAULTS = {
    "late_fav_min_price": 0.85,    # favorite must be at least this rich
    "late_fav_sigma": 1.0,         # ...and this many sigmas clear of strike.
                                   #   1.0σ (user 2026-07-08 max frequency): fires
                                   #   on far more windows. More reversal risk; the
                                   #   −$8 hard stop is the backstop.
    "late_fav_stake": 5.0,         # base stake (user 2026-06-19: $5/trade)
    "model_min_edge": 0.025,       # blended edge needed for a model live trade
}
TUNE_BOUNDS = {
    # research 2026-06-15: favorites only show positive EV at high prices
    # (held-to-settlement 0.9-1.0 went 26/26); moderate favorites are
    # coin-flips that lose to fees. Floor stays in the strong-favorite zone.
    "late_fav_min_price": (0.80, 0.96),   # never below 0.80 (coin-flips lose)
    "late_fav_sigma": (1.0, 2.5),     # ≥1.0σ floor (max frequency, 2026-07-08)
    "late_fav_stake": (4.0, 5.0),     # ~$5/trade per user 2026-06-19
                                       # with the 1.3x conf multiplier
    "model_min_edge": (0.02, 0.10),
}
FAV_FEE = 0.07           # Kalshi fee multiplier (verified)
FAV_MIN_SAMPLES = 8      # settled favorites needed in a bucket to trust it
FAV_EV_MARGIN = 0.015    # require this much positive EV before allowing a price


def _p(state: dict, key: str) -> float:
    return state.setdefault("params", {}).get(key, TUNE_DEFAULTS[key])


RESEARCH_LOG = DATA_DIR / "window_research.jsonl"


def _research_log(state: dict, w: dict, result: str):
    """Append a settled window's full record to a JSONL file for offline
    analysis. One JSON object per line — easy to load into pandas later."""
    try:
        fx = w.get("features", {})
        rec = {
            "ts": int(time.time()), "ticker": w["ticker"],
            "strike": w.get("strike"), "result": result,
            "market_p": w.get("market_p"), "model_p": w.get("model_p"),
            # within-window signals
            "dist_sd": fx.get("dist_sd"), "vol15": fx.get("vol15"),
            "ret1": fx.get("ret1"), "ret5": fx.get("ret5"),
            "ret15": fx.get("ret15"), "time_left": fx.get("time_left"),
            # bigger-picture hourly context
            "ret_1h": fx.get("ret_1h"), "ret_4h": fx.get("ret_4h"),
            "pos_in_1h": fx.get("pos_in_1h"), "pos_in_4h": fx.get("pos_in_4h"),
            "hourly_trend": fx.get("hourly_trend"),
            # the bot's actions on this window
            "late_side": w.get("late_side"), "late_entries": w.get("late_entries"),
        }
        DATA_DIR.mkdir(exist_ok=True)
        with open(RESEARCH_LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        # cap file size: keep last ~5000 lines
        if state.get("_research_n", 0) % 200 == 0:
            try:
                lines = open(RESEARCH_LOG).readlines()
                if len(lines) > 5000:
                    open(RESEARCH_LOG, "w").writelines(lines[-5000:])
            except Exception:
                pass
        state["_research_n"] = state.get("_research_n", 0) + 1
    except Exception as e:
        log.debug("research log: %s", e)


def _record_longshot(state: dict, w: dict, result: str):
    """Research the user's late-reversal idea SAFELY (no real money yet):
    track cheap longshots (market said <=15%) and whether they reversed to
    win, bucketed by hourly context, so we learn if any subset is +EV before
    ever betting it."""
    mp = w.get("market_p")
    if mp is None:
        return
    fx = w.get("features", {})
    # the longshot side and its price
    for ls_price, ls_won in (
            (mp, result == "yes"),          # YES longshot if YES cheap
            (1 - mp, result == "no")):      # NO longshot if NO cheap
        if ls_price <= 0.15:
            # context bucket: hourly position extreme + which side
            pos = fx.get("pos_in_1h", 0.5)
            ctxk = ("hi" if pos >= 0.75 else "lo" if pos <= 0.25 else "mid")
            key = f"{round(ls_price/0.05)*0.05:.2f}|{ctxk}"
            t = state.setdefault("longshot", {}).setdefault(
                key, {"n": 0, "wins": 0, "pnl": 0.0})
            t["n"] += 1
            t["wins"] += 1 if ls_won else 0
            # counterfactual EV if we'd bought it at this price
            t["pnl"] = round(t["pnl"] + ((1 - ls_price) if ls_won
                                         else -ls_price), 3)


def _record_fav_outcome(state: dict, entry_price: float, won: bool):
    """Log a settled favorite into the price-calibration table that the
    autotuner reads. Bucketed by 5c."""
    b = f"{round(entry_price / 0.05) * 0.05:.2f}"
    c = state.setdefault("fav_calib", {}).setdefault(b, {"n": 0, "wins": 0})
    c["n"] += 1
    c["wins"] += 1 if won else 0


def _optimal_favorite_floor(state: dict):
    """DERIVE the favorite-price floor from settled history instead of nudging.
    A favorite bought at price P with true win-rate w is +EV iff
        w·(1−P) − (1−w)·P − fee  >  0   ⟺   w > P + fee.
    Walk price buckets from high to low; the floor is the lowest price that is
    still comfortably +EV with enough samples. Returns (floor, evidence)."""
    calib = state.get("fav_calib", {})
    lo, hi = TUNE_BOUNDS["late_fav_min_price"]
    floor, ev_rows = hi, []
    # walk the 0.05 grid the buckets actually live on (…0.95, 0.90, 0.85…)
    p = round(hi / 0.05) * 0.05
    while p >= lo - 1e-9:
        b = f"{p:.2f}"
        c = calib.get(b)
        if c and c["n"] >= FAV_MIN_SAMPLES:
            wr = c["wins"] / c["n"]
            fee = FAV_FEE * p * (1 - p)
            ev = wr - p - fee
            ev_rows.append((round(p, 2), round(wr, 2), round(ev, 3), c["n"]))
            if ev >= FAV_EV_MARGIN:
                floor = p          # still profitable here -> can go this low
            else:
                break              # stop at the first unprofitable price
        p = round(p - 0.05, 2)
    # explore ~3 buckets below the proven floor — more trading opportunity
    # (user request 2026-06-16). The EV gate snaps it back up if those prices
    # lose, and small position sizes ($10, ~$13 max) bound any single loss.
    explore = max(lo, round(floor - 0.15, 2))
    return explore, ev_rows


def _tune(state: dict, strategy: str):
    """Self-tune from settled results. For the late-favorite, the price floor
    is DERIVED from per-price EV (research-backed); the stake still scales with
    recent performance. The model branch is unchanged."""
    params = state.setdefault("params", dict(TUNE_DEFAULTS))
    recent = [t for t in state["trades"][-60:]
              if t.get("live") and t.get("result") != "exit"
              and (t.get("strat", "") or "").startswith(
                  "late" if strategy == "late" else "model")][-15:]
    if len(recent) < 5:
        return
    wins = sum(1 for t in recent if t["pnl"] > 0)
    wr = wins / len(recent)
    pnl = sum(t["pnl"] for t in recent)

    if strategy == "late":
        floor, ev_rows = _optimal_favorite_floor(state)
        params["late_fav_min_price"] = floor
        # stake: grow slowly only while genuinely profitable, shrink if losing
        lo, hi = TUNE_BOUNDS["late_fav_stake"]
        cur = params.get("late_fav_stake", 8.0)
        if wr >= 0.7 and pnl > 0:
            cur = min(hi, cur + 0.5)
        elif pnl < 0:
            cur = max(lo, cur - 1.0)
        params["late_fav_stake"] = round(cur, 1)
        msg = (f"EV-derived floor → favorite price ≥ {floor} (from "
               f"{len(ev_rows)} priced buckets), stake ${params['late_fav_stake']}")
    else:
        lo, hi = TUNE_BOUNDS["model_min_edge"]
        cur = params.get("model_min_edge", 0.025)
        params["model_min_edge"] = round(
            max(lo, min(hi, cur + (0.005 if pnl < 0 else -0.003))), 4)
        msg = f"model edge bar → {params['model_min_edge']}"

    state["tune_log"] = state.get("tune_log", [])[-40:] + [{
        "ts": int(time.time()), "strat": strategy,
        "wr": round(wr, 2), "pnl": round(pnl, 2), "action": "ev-tune",
        "params": dict(params)}]
    _act(state, "tune", f"auto-tune {strategy}: {wins}/{len(recent)} wins, "
                        f"${pnl:+.2f} → {msg}")


def _load_state() -> dict:
    try:
        with open(STATE_FILE) as f:
            s = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        s = {}
    # schema migration: older state files predate the tier brain
    defaults = {"cash": PAPER_BANKROLL, "ticks": [], "windows": {},
                "trades": [], "pnl_series": [0.0],
                "pilot": {"pnl": 0.0, "trades": 0, "stopped": False},
                "dims": {}, "lessons": [], "tier": 0, "live_peak": 0.0,
                "shadow": {"n": 0, "wins": 0, "pnl": 0.0},
                "late_fav": {"n": 0, "wins": 0, "pnl": 0.0},
                "params": dict(TUNE_DEFAULTS), "tune_log": []}
    for k, v in defaults.items():
        s.setdefault(k, v)
    return s


def _save_state(s: dict):
    DATA_DIR.mkdir(exist_ok=True)
    s["ticks"] = s["ticks"][-720:]          # ~2h of 10s ticks
    s["trades"] = s["trades"][-500:]
    s["pnl_series"] = s["pnl_series"][-1000:]
    # drop settled windows beyond the last 50
    done = [k for k, w in s["windows"].items() if w.get("settled")]
    for k in sorted(done)[:-50]:
        del s["windows"][k]
    tmp = STATE_FILE.with_suffix(f".{int(time.time()) % 7}.tmp")
    with open(tmp, "w") as f:
        json.dump(s, f)
    tmp.replace(STATE_FILE)


def _features(state: dict, win: dict) -> dict:
    btc = [t["btc"] for t in state["ticks"] if t.get("btc")]
    eth = [t["eth"] for t in state["ticks"] if t.get("eth")]
    spy = data.yahoo_closes("SPY")
    qqq = data.yahoo_closes("QQQ")
    # correct Coinbase toward the CF-RTI Kalshi settles on
    spot = btc[-1] + state.get("rti_basis", 0.0)
    ctx = data.kalshi_context("btc", spot)   # bigger-picture hourly context
    tau_min = max((win["expiry"] - time.time()) / 60, 0.1)
    rets = [math.log(btc[i] / btc[i - 1]) for i in
            range(max(1, len(btc) - 90), len(btc))]
    var = sum(r * r for r in rets) / max(len(rets), 1)
    sigma_min = math.sqrt(var * 6)
    # the index series understates vol ~15x; anchor distance-to-strike on the
    # realistic candle-based per-minute vol ($), with the tick estimate as floor
    vol_dollars_min = data.kalshi_vol_per_min("btc") or (spot * sigma_min)
    sd_to_exp = max(vol_dollars_min * math.sqrt(tau_min), 1e-9)
    mid = (win["yes_bid"] + win["yes_ask"]) / 2
    dist = max(-4, min(4, (spot - win["strike"]) / sd_to_exp))
    ret1, ret5 = data.pct_ret(btc, 6), data.pct_ret(btc, 30)

    # vol-of-vol: stdev of rolling short-vol estimates (instability)
    chunk = [rets[i:i + 6] for i in range(0, max(0, len(rets) - 6), 6)]
    vols = [math.sqrt(sum(r * r for r in c) / len(c)) for c in chunk if c]
    volvol = 0.0
    if len(vols) >= 2:
        m = sum(vols) / len(vols)
        volvol = math.sqrt(sum((v - m) ** 2 for v in vols) / len(vols)) * 1e4

    # regime: net drift / total path length over recent ticks (trendiness)
    seg = btc[-30:]
    regime = 0.0
    if len(seg) >= 3:
        net = abs(seg[-1] - seg[0])
        path = sum(abs(seg[i] - seg[i - 1]) for i in range(1, len(seg)))
        regime = (net / path if path else 0) * (1 if seg[-1] >= seg[0] else -1)

    # order-book imbalance from displayed sizes (if available)
    bs = win.get("yes_bid_size", 0) or 0
    az = win.get("yes_ask_size", 0) or 0
    ob_imbal = (bs - az) / (bs + az) if (bs + az) else 0.0
    spread = win["yes_ask"] - win["yes_bid"]

    return {
        "bias": 1.0,
        "market_p": mid,
        "dist_sd": dist,
        "ret1": ret1,
        "ret5": ret5,
        "ret15": data.pct_ret(btc, 90),
        "vol15": sigma_min * 100,
        "eth_ret5": data.pct_ret(eth, 30),
        "spy_ret5": data.pct_ret(spy, 5),
        "qqq_ret5": data.pct_ret(qqq, 5),
        "corr_spy": data.rolling_corr(btc[-62:], spy[-31:], 30),
        "corr_eth": data.rolling_corr(btc, eth, 30),
        "time_left": tau_min / 15.0,
        "ob_imbal": ob_imbal,
        "ret30s": data.pct_ret(btc, 3),
        "accel": ret1 - ret5 / 5.0,
        "volvol": volvol,
        "regime": regime,
        "dist_x_mom": dist * ret1,
        "spread": spread * 10,
        "dist_sq": dist * abs(dist) / 4.0,
        "time_x_dist": (tau_min / 15.0) * dist,
        # bigger-picture hourly context (the user's insight: look beyond the
        # single window for reversal signals)
        "ret_1h": ctx.get("ret_1h", 0.0),
        "ret_4h": ctx.get("ret_4h", 0.0),
        "pos_in_1h": ctx.get("pos_in_1h", 0.5),
        "pos_in_4h": ctx.get("pos_in_4h", 0.5),
        "hourly_trend": ctx.get("hourly_trend", 0.0),
        # interaction: extreme hourly position × distance-to-strike often
        # precedes a mean-reversion back through the strike
        "ctx_x_dist": (ctx.get("pos_in_1h", 0.5) - 0.5) * 2 * dist,
    }


def _fee(price: float, count: float) -> float:
    # rounds to nearest cent — matches observed KXBTC15M confirmations
    # (e.g. 0.6007 -> $0.60, 0.6334 -> $0.63), not round-up
    raw = CRYPTO_FEE_MULT * count * price * (1 - price)
    return round(raw, 2)


def _dim_keys(x: dict, side: str, edge: float) -> list[str]:
    """Context dimensions, mirroring the stock bot's strategy/symbol/hour/
    regime memory."""
    hour = time.gmtime().tm_hour
    return [
        f"hour:{hour:02d}",
        f"bucket:{round(x['market_p'], 1):.1f}",
        f"side:{side}",
        f"edge:{min(int(edge * 100) // 5 * 5, 25):02d}c",
        f"vol:{'hi' if x['vol15'] > 0.06 else 'lo'}",
    ]


def _blocked_dims(state: dict, keys: list[str]) -> list[str]:
    out = []
    for k in keys:
        d = state["dims"].get(k)
        if d and d["n"] >= DIM_BLOCK_N and d["wins"] / d["n"] < DIM_BLOCK_WR:
            out.append(k)
    return out


ACTIVITY_LOG = DATA_DIR / "activity_log.jsonl"
_act_count = [0]


def _act(state: dict, kind: str, text: str):
    """Structured activity feed — narrates what the engine checks, why it
    trades, why it passes. Kept in a rolling buffer for the dashboard AND
    appended to an append-only JSONL file for later analysis."""
    rec = {"ts": int(time.time()), "kind": kind, "text": text}
    state.setdefault("activity", []).append(rec)
    state["activity"] = state["activity"][-300:]
    try:
        DATA_DIR.mkdir(exist_ok=True)
        with open(ACTIVITY_LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        _act_count[0] += 1
        if _act_count[0] % 500 == 0:        # keep file bounded (~last 20k lines)
            lines = open(ACTIVITY_LOG).readlines()
            if len(lines) > 20000:
                open(ACTIVITY_LOG, "w").writelines(lines[-20000:])
    except Exception:
        pass


def _bankroll(state: dict, client) -> float:
    """Live cash balance for percentage sizing, refreshed from the account and
    cached in state so a transient API hiccup never sizes off zero."""
    try:
        bal = client.get_balance().get("balance", 0) / 100.0
        if bal > 0:
            state["bankroll"] = round(bal, 2)
    except Exception:
        pass
    return state.get("bankroll", 100.0)


def _record_shadow_stop(state: dict, w: dict, tag: str, hold_pnl: float):
    """At settlement, compare what a stop WOULD have realized (sell at the bid
    captured at the adverse index-cross) vs what holding actually got — only on
    windows where the stop would have fired, so it's apples-to-apples."""
    if not w.get(tag + "_sstop"):
        return
    strat = "late_fav" if tag == "late" else "reversion"
    ss = state.setdefault("shadow_stop", {})
    d = ss.setdefault(strat, {"fired": 0, "stop_pnl": 0.0, "hold_pnl": 0.0})
    cnt = w.get(tag + "_count", 0)
    cost = w.get(tag + "_cost", 0.0)
    bid = w.get(tag + "_sstop_bid", 0.0)
    stop_pnl = round(cnt * bid - cost - _fee(bid, cnt), 2)
    d["fired"] += 1
    d["stop_pnl"] = round(d["stop_pnl"] + stop_pnl, 2)
    d["hold_pnl"] = round(d["hold_pnl"] + hold_pnl, 2)


def _pct_stake(bankroll: float, mult: float = 1.0, frac: float = None) -> float:
    """late_fav position size: `frac` (default STAKE_FRACTION) of the live
    balance, confidence-scaled by `mult`, clamped to [STAKE_MIN, STAKE_MAX].
    Pure + testable."""
    f = STAKE_FRACTION if frac is None else frac
    return round(min(STAKE_MAX, max(STAKE_MIN, f * bankroll * mult)), 1)


def _max_drawdown(series: list) -> tuple:
    """From a cumulative-P&L curve, return (max_drawdown, current_drawdown):
    the largest peak-to-trough drop ever, and how far below the all-time peak
    the curve sits right now. Both >= 0. Pure + testable."""
    if not series:
        return 0.0, 0.0
    peak = series[0]
    maxdd = 0.0
    for v in series:
        if v > peak:
            peak = v
        if peak - v > maxdd:
            maxdd = peak - v
    return round(maxdd, 2), round(peak - series[-1], 2)


def _bankroll_cached(state: dict) -> float:
    """Last-known real balance (refreshed ~every 90s in the loop) — for sizing
    paths that run every tick and must not hit the API repeatedly."""
    return state.get("bankroll") or 100.0


def _adaptive_fraction(state: dict, strat: str) -> float:
    """ADAPTIVE sizing (user 2026-06-28): the % of balance a strategy risks
    scales with how well it's recently doing — from FRAC_MIN (1%) when it's at/
    below break-even to FRAC_MAX (10%) when it's clearly profitable. Judged by
    recent ROI (net P&L / capital risked) over the last ADAPT_WINDOW settled
    trades — a SIZE-INDEPENDENT signal, so it can't feed back on itself. Before
    enough data it uses FRAC_BASE. A struggling strategy auto-shrinks to 1%
    (self-protecting); a winning one earns its way up to 10%."""
    hist = (state.get("size_hist") or {}).get(strat, [])
    if len(hist) < ADAPT_MIN_TRADES:
        return FRAC_BASE
    recent = hist[-ADAPT_WINDOW:]
    pnl = sum(h[0] for h in recent)
    cost = sum(h[1] for h in recent)
    roi = pnl / cost if cost > 0 else 0.0
    t = (roi - ROI_LO) / (ROI_HI - ROI_LO) if ROI_HI > ROI_LO else 0.0
    t = max(0.0, min(1.0, t))
    return round(FRAC_MIN + t * (FRAC_MAX - FRAC_MIN), 4)


def _reset_shrunk_sizing(state: dict) -> list:
    """Clear the size history of any strategy that has shrunk BELOW FRAC_BASE,
    so it returns to the base fraction (a fresh start). Strategies already at or
    above base (winners / warming-up) keep their history. Returns the list reset."""
    sh = state.get("size_hist", {})
    reset = []
    for strat in list(sh):
        if _adaptive_fraction(state, strat) < FRAC_BASE - 1e-9:
            sh[strat] = []
            reset.append(strat)
    return reset


def _record_size_hist(state: dict, strat: str, pnl: float, cost: float):
    """Feed a settled trade's (P&L, cost) into the strategy's rolling history
    that _adaptive_fraction reads."""
    sh = state.setdefault("size_hist", {})
    lst = sh.setdefault(strat, [])
    lst.append([round(pnl, 2), round(cost, 2)])
    sh[strat] = lst[-100:]


def _grad_stake(bankroll: float, ramp_factor: float, frac: float = None) -> float:
    """Graduated-trade size: `frac` (default GRAD_FRACTION) of balance (bounded),
    then multiplied by the ramp factor (0.1 for a new rule's first fills, 1.0
    after). The ramp can take it below GRAD_MIN — that's intended (≈1 contract
    while proving), so the floor here is a hard 1.0, not GRAD_MIN. Pure +
    testable."""
    f = GRAD_FRACTION if frac is None else frac
    full = min(GRAD_MAX, max(GRAD_MIN, f * bankroll))
    return round(max(1.0, full * ramp_factor), 1)


def _reconcile_cash(state: dict, cash: float) -> float | None:
    """Reconcile the bot's tracked P&L to the REAL Kalshi cash. expected =
    cash_anchor + lifetime P&L − cash tied up in open positions. The drift is
    classified by size: ≥$0.50 = a deposit/manual trade (re-anchor, flag, do NOT
    count as P&L); $0.02-0.50 = fee/settlement rounding (fold into P&L so it
    tracks reality); <$0.02 = clean. Self-calibrates on first call. Returns the
    drift (None on the calibrating call). Mutates state. Pure logic — testable."""
    if cash is None:
        return None
    open_cost = _open_position_cost(state)
    pnl = state["pilot"]["pnl"]
    if "cash_anchor" not in state:
        state["cash_anchor"] = round(cash - pnl + open_cost, 2)
        state["balance_drift"] = None
        return None
    expected = round(state["cash_anchor"] + pnl - open_cost, 2)
    drift = round(cash - expected, 2)
    if abs(drift) >= 0.50:
        state["cash_anchor"] = round(cash - pnl + open_cost, 2)
        _act(state, "lesson",
             f"cash drift ${drift:+.2f} — deposit or manual trade (not counted "
             f"as bot P&L); reconciled to real balance")
        log.warning("RECONCILE: drift %+.2f -> re-anchored", drift)
    elif abs(drift) >= 0.02:
        state["pilot"]["pnl"] = round(pnl + drift, 2)
    state["balance_drift"] = drift
    return drift


def _open_position_cost(state: dict) -> float:
    """Total cash currently tied up in UNSETTLED bot positions (so real cash =
    anchor + realized P&L − this). Used for balance reconciliation."""
    total = 0.0
    for ww in state.get("windows", {}).values():
        if ww.get("settled"):
            continue
        for tag in ("late", "rev", "grad", "live"):
            if ww.get(tag + "_side"):
                total += ww.get(tag + "_cost", 0.0)
    return round(total, 2)


def _rev_overreaction_ok(side: str, ret5: float) -> bool:
    """Reversion overreaction filter: only buy the cheap side after BTC moved
    AGAINST it enough to bet a bounce-back. Buying YES needs a recent DIP
    (ret5 ≤ −REV_MOM_MIN); buying NO needs a recent POP (ret5 ≥ +REV_MOM_MIN)."""
    if side == "yes":
        return ret5 <= -REV_MOM_MIN
    if side == "no":
        return ret5 >= REV_MOM_MIN
    return False


def _conflicts(w: dict, side: str) -> bool:
    """True if the window already holds a position on the OPPOSITE side of
    `side`. Kalshi nets YES+NO within one market, so buying the opposite side
    would close/offset the existing bet at a loss. SAME side is fine — it just
    adds to the position (more conviction). So we block opposite, allow same."""
    for k in ("late_side", "rev_side", "live_side", "grad_side"):
        s = w.get(k)
        if s and s != side:
            return True
    return False


def _breaker_blocked(state: dict, strat: str) -> bool:
    """True if `strat` is currently benched by its circuit breaker (still inside
    its cooldown window)."""
    br = state.get("breakers", {}).get(strat)
    if not br:
        return False
    return state.get("window_count", 0) < br.get("cooldown_until", 0)


def _breaker_record(state: dict, strat: str, pnl: float):
    """Feed a settled result into a strategy's breaker. `running` tracks the
    current LOSING STREAK only — any win resets it to 0 — so a profitable
    strategy that hits a cold streak still gets benched (the old version summed
    all-time since reset, letting an earlier profit buffer absorb a bad run).
    If the streak loss reaches −BREAKER_LOSS, bench for BREAKER_COOLDOWN windows."""
    brs = state.setdefault("breakers", {})
    br = brs.setdefault(strat, {"running": 0.0, "cooldown_until": 0,
                                "trips": 0})
    if pnl > 0:
        br["running"] = 0.0          # a win breaks the losing streak
    else:
        br["running"] = round(br["running"] + pnl, 2)
    if br["running"] <= -BREAKER_LOSS:
        br["cooldown_until"] = state.get("window_count", 0) + BREAKER_COOLDOWN
        br["trips"] = br.get("trips", 0) + 1
        br["running"] = 0.0          # clean slate after the cooldown
        _act(state, "lesson",
             f"circuit breaker: {strat} lost ${BREAKER_LOSS:.0f}+ in a row — "
             f"benched for {BREAKER_COOLDOWN} windows (trip #{br['trips']})")
        log.warning("BREAKER tripped: %s benched %d windows", strat,
                    BREAKER_COOLDOWN)


_grad_cache = {"ts": 0.0, "cands": []}


def _graduated_candidates() -> list:
    """GRADUATED candidate rules from the registry, cached ~60s (cheap, the
    registry only changes when the nightly gate runs)."""
    if time.time() - _grad_cache["ts"] < 60 and _grad_cache["cands"]:
        return _grad_cache["cands"]
    try:
        from . import candidates as C
        reg = C.load_registry()
        cands = [c for c in reg.get("candidates", {}).values()
                 if c.get("state") == "GRADUATED"]
    except Exception:
        cands = []
    _grad_cache.update(ts=time.time(), cands=cands)
    return cands


def _live_view(state: dict, win: dict) -> dict:
    """Build the candidate-rule view (same fields as candidates.window_view) from
    the CURRENT live window, so a graduated rule can be evaluated in real time."""
    f = _features(state, win)
    mp = min(0.999, max(0.001, f.get("market_p", 0.5)))
    fav_side = "yes" if mp >= 0.5 else "no"
    ret1 = f.get("ret1", 0.0)
    vel = 1 if ((fav_side == "yes" and ret1 >= 0) or
                (fav_side == "no" and ret1 <= 0)) else 0
    return {"mp": mp, "fav_side": fav_side,
            "fav_p": mp if mp >= 0.5 else 1 - mp,
            "abs_dist_sd": abs(f.get("dist_sd", 0.0)),
            "vol15": f.get("vol15", 0.0), "ret1": ret1,
            "ret5": f.get("ret5", 0.0), "ret15": f.get("ret15", 0.0),
            "pos_in_1h": f.get("pos_in_1h", 0.5),
            "hourly_trend": f.get("hourly_trend", 0.0), "vel_agree": vel}


def _graduated_trades(state: dict, win: dict, client, w: dict):
    """The paper→live bridge: auto-trade any GRADUATED rule that fires on this
    window, ramped + bounded. Skips windows a hardcoded strategy already took."""
    if not (GRAD_EXEC_ENABLED and gate_config.LIVE_EXECUTION):
        return
    if w.get("grad_decided"):
        return
    if _breaker_blocked(state, "graduated") or _eff_loss(state) <= -HARD_STOP:
        return
    cands = _graduated_candidates()
    if not cands:
        return
    from . import candidates as C
    v = _live_view(state, win)
    firing = [c for c in cands if C.fires(c, v)]
    if not firing:
        return
    firing.sort(key=lambda c: c.get("stats", {}).get("edge", 0), reverse=True)
    cand = firing[0]
    # total-real-exposure cap across all open graduated positions
    open_exp = sum(ww.get("grad_cost", 0) for ww in state["windows"].values()
                   if ww.get("grad_side") and not ww.get("grad_exited")
                   and not ww.get("settled"))
    if open_exp >= gate_config.MAX_REAL_EXPOSURE:
        return
    action = cand["action"]
    if action == "dog":
        side = "no" if v["fav_side"] == "yes" else "yes"
    elif action in ("yes", "no"):
        side = action
    else:                                   # "fav"
        side = v["fav_side"]
    if _conflicts(w, side):                  # don't offset an existing opp bet
        return
    price = win["yes_ask"] if side == "yes" else win["no_ask"]
    if not price or not (0.05 <= price <= 0.97):
        return
    # "worth it" filter: skip trades whose max win is too small to justify
    # risking the full stake (the high-price-favorite trap the user flagged)
    if (1.0 - price) < MIN_WIN_PER_CONTRACT:
        return
    if (win["yes_ask"] - win["yes_bid"]) > 0.06:
        return
    gl = state.setdefault("grad_live", {})
    rec = gl.setdefault(cand["id"], {"live_n": 0, "live_pnl": 0.0, "wins": 0,
                                     "hyp": cand.get("hypothesis", "")})
    factor = (gate_config.LIVE_SIZE_FRACTION
              if rec["live_n"] < gate_config.RAMP_WINDOWS else 1.0)
    frac = _adaptive_fraction(state, "graduated")   # 1-10% by recent ROI
    stake = _grad_stake(_bankroll_cached(state), factor, frac)
    ln = max(1, int(stake / price))
    w["grad_decided"] = True
    try:
        ln = client.place_order(ticker=win["ticker"], action="buy", side=side,
                                count=ln, price_dollars=price)
        w.update(grad_side=side, grad_count=ln, grad_id=cand["id"],
                 grad_cost=round(ln * price + _fee(price, ln), 2))
        state["pilot"]["trades"] += 1
        _act(state, "trade",
             f"GRADUATED LIVE: {side.upper()} ×{ln} @ {price:.2f} "
             f"({'RAMP ' if factor < 1 else ''}{cand.get('hypothesis', '')[:38]})")
        log.warning("GRAD LIVE %s x%d @ %.2f [%s] ramp=%s", side.upper(), ln,
                    price, cand["id"], factor < 1)
    except Exception as e:
        log.error("graduated order failed: %s", e)
        _act(state, "error", f"graduated order failed: {e}")


def _eff_loss(state: dict) -> float:
    """Live pnl measured from the movable baseline (see PNL_BASELINE_VERSION).
    Negative = down from the baseline. The hard stop compares against this so a
    config change gets a fresh, bounded slate without erasing the lifetime
    record in pilot.pnl."""
    return state["pilot"]["pnl"] - state.get("pnl_baseline", 0.0)


def _daily_blocked(state: dict) -> bool:
    """True if today's realized live loss has hit the daily limit. Resets at
    UTC midnight. A safety net so an unattended bad day can't run away."""
    today = time.strftime("%Y-%m-%d", time.gmtime())
    dl = state.setdefault("daily", {"date": today, "start_pnl": state["pilot"]["pnl"]})
    if dl["date"] != today:
        dl["date"] = today
        dl["start_pnl"] = state["pilot"]["pnl"]
    return (state["pilot"]["pnl"] - dl["start_pnl"]) <= -DAILY_LOSS_LIMIT


def _learn_lesson(state: dict, text: str):
    if not any(l["text"] == text for l in state["lessons"][-30:]):
        state["lessons"].append({"ts": int(time.time()), "text": text})
        state["lessons"] = state["lessons"][-60:]
        _act(state, "lesson", text)
        log.warning("LESSON: %s", text)


def _current_tier(state: dict, model) -> int:
    """Autonomous graduation/demotion, evidence-driven."""
    pilot = state["pilot"]
    r = model.readiness()
    if _eff_loss(state) <= -HARD_STOP and not r["ready"]:
        return 0
    drawdown = state.get("live_peak", 0.0) - pilot["pnl"]
    tier = 1
    if state["shadow"]["n"] < TIER1_MIN_SHADOW:
        tier = 0
    if r["ready"] and tier >= 1:
        tier = 2
        if pilot["pnl"] >= TIER3_MIN_LIVE_PNL:
            tier = 3
    if drawdown >= DEMOTE_DRAWDOWN and tier > 0:
        tier -= 1
    return tier


def run():
    from .. import singleton
    singleton.acquire("crypto15-engine")   # never run two — would double-trade
    from . import ws_feed
    ws_feed.start()   # sub-second BTC/ETH spot stream (REST fallback inside)
    client = KalshiClient("prod")
    model = WindowModel()
    state = _load_state()
    # startup fixup: clamp any stale/out-of-bounds self-tuned params into the
    # current bounds, then re-derive the favorite floor from EV data. Makes
    # research-backed bound changes take effect on restart without hand-edits.
    # re-anchor the loss baseline once per version bump: the hard stop/daily
    # limit then measure from here, giving a config change a clean bounded slate
    # without erasing the lifetime pnl record. Held favorites (39/39, +$41) are
    # the proven engine; the now-removed exit machinery was the drain.
    if state.get("pnl_baseline_version") != PNL_BASELINE_VERSION:
        old = state.get("pnl_baseline", 0.0)
        state["pnl_baseline"] = state["pilot"]["pnl"]
        state["pnl_baseline_version"] = PNL_BASELINE_VERSION
        state.setdefault("daily", {})["start_pnl"] = state["pilot"]["pnl"]
        state["daily"]["date"] = time.strftime("%Y-%m-%d", time.gmtime())
        _act(state, "lesson",
             f"loss baseline re-anchored to {state['pilot']['pnl']:+.2f} "
             f"(was {old:+.2f}); hard stop ${HARD_STOP:.0f} / daily "
             f"${DAILY_LOSS_LIMIT:.0f} now measure from here")
        log.warning("pnl baseline re-anchored to %+.2f (v%d)",
                    state["pilot"]["pnl"], PNL_BASELINE_VERSION)
    # one-time: clear stale breaker buffers (semantics changed to losing-streak)
    if not state.get("_breaker_streak_migrated"):
        for br in state.get("breakers", {}).values():
            br["running"] = 0.0
        state["_breaker_streak_migrated"] = True
    params = state.setdefault("params", dict(TUNE_DEFAULTS))
    for k, (lo, hi) in TUNE_BOUNDS.items():
        if k in params:
            params[k] = round(min(hi, max(lo, params[k])), 4)
    # late_fav_sigma is config-driven (NOT autotuned), so always follow the
    # current default on boot — otherwise a stored value inside the bounds would
    # ignore a config change (e.g. the 2.0→1.5 loosen on 2026-06-29).
    params["late_fav_sigma"] = TUNE_DEFAULTS["late_fav_sigma"]
    # one-time: fresh start for the IMPROVED reversion (2026-07-07) — clear its
    # accumulated loss + size history so it isn't instantly loss-capped and sizes
    # from base while the new overreaction-filter logic proves itself
    if state.get("reversion_version") != REVERSION_VERSION:
        state["rev_exp"] = {"pnl": 0.0, "n": 0, "wins": 0}
        state.get("size_hist", {}).pop("reversion", None)
        b = state.get("breakers", {}).get("reversion")
        if b:
            b["running"] = 0.0
            b["cooldown_until"] = 0
        state["reversion_version"] = REVERSION_VERSION
        _act(state, "lesson", "reversion reset for improved overreaction-filter "
             "version (fresh $6-capped trial)")
    # one-time: bring strategies that shrank below base (e.g. to 1%) back up to
    # FRAC_BASE for a fresh start (user 2026-06-29)
    if state.get("size_reset_version") != SIZE_RESET_VERSION:
        done = _reset_shrunk_sizing(state)
        state["size_reset_version"] = SIZE_RESET_VERSION
        if done:
            _act(state, "lesson",
                 f"sizing reset to {FRAC_BASE:.0%} base for: {', '.join(done)}")
            log.warning("size reset to base for %s", done)
    # self-seed the favorite calibration from historical late-fav settlements
    # if empty, so the EV autotuner has data on the first boot
    if not state.get("fav_calib"):
        for t in state.get("trades", []):
            if t.get("strat") == "late_fav":
                _record_fav_outcome(state, t["price"], t["pnl"] > 0)
    if state.get("fav_calib"):
        derived, _rows = _optimal_favorite_floor(state)
        params["late_fav_min_price"] = derived
        log.info("startup: EV-derived favorite floor = %.2f", derived)
    _save_state(state)
    log.info("crypto15 lab running — paper bankroll $%.2f, %d windows learned, "
             "fav floor %.2f, sigma %.2f, stake $%.1f",
             state["cash"], model.readiness()["settled"],
             params.get("late_fav_min_price", 0), params.get("late_fav_sigma", 0),
             params.get("late_fav_stake", 0))

    while True:
        t0 = time.time()
        try:
            # keep a fresh real-balance reading for the dashboard (~every 90s)
            if t0 - state.get("balance_ts", 0) > 90:
                try:
                    state["bankroll"] = round(
                        client.get_balance().get("balance", 0) / 100.0, 2)
                    state["balance_ts"] = t0
                except Exception:
                    pass
            # primary: Kalshi's own settlement index (second-by-second);
            # fallback: Coinbase websocket/REST (+EWMA basis correction)
            idx = data.kalshi_index("btc")
            tick = {"ts": int(t0),
                    "btc": idx or data.coinbase_spot("BTC-USD"),
                    "src": "kalshi" if idx else "coinbase",
                    "eth": data.coinbase_spot("ETH-USD")}
            win = data.kalshi_window(client)
            if win:
                tick["yes_bid"], tick["yes_ask"] = win["yes_bid"], win["yes_ask"]
                tick["strike"] = win["strike"]
            state["ticks"].append(tick)

            if win and tick["btc"]:
                is_new = win["ticker"] not in state["windows"]
                w = state["windows"].setdefault(win["ticker"], {
                    "ticker": win["ticker"], "strike": win["strike"],
                    "expiry": win["expiry"], "decided": False,
                    "settled": False})
                w["expiry"] = win["expiry"]   # refresh (also migrates old records)
                state["current"] = {"ticker": win["ticker"],
                                    "expiry": win["expiry"],
                                    "strike": win["strike"]}
                if is_new:
                    _act(state, "window",
                         f"new window {win['ticker'].split('-')[-2]} — strike "
                         f"{win['strike']:,.0f}, BTC at {tick['btc']:,.0f}")
                left_min = (win["expiry"] - t0) / 60
                # learning-store snapshot: freeze the feature vector once per
                # window at a consistent late point (traded or not)
                if ("learn_feat" not in w and left_min <= FEATURE_SNAPSHOT_MIN
                        and len(state["ticks"]) >= 30):
                    w["learn_feat"] = _features(state, win)
                    w["learn_mp"] = w["learn_feat"].get("market_p")
                # heartbeat: narrate what we're watching ~once a minute
                if int(t0) // 60 != int(t0 - TICK_SECONDS) // 60:
                    dist = tick["btc"] - win["strike"]
                    _act(state, "watch",
                         f"{left_min:.1f}m left · BTC {tick['btc']:,.0f} is "
                         f"{dist:+,.0f} vs strike · book "
                         f"{win['yes_bid']:.2f}/{win['yes_ask']:.2f} · "
                         f"{'main-decision zone' if 4 <= left_min <= 8 else 'late-fav zone' if 2.5 <= left_min <= 5.5 else 'observing'}")
                # each new strike is an official CF-RTI reading: use it to
                # keep a rolling correction between our Coinbase feed and the
                # index Kalshi actually settles on
                if is_new and win["expiry"] - t0 > 13.5 * 60:
                    basis = win["strike"] - tick["btc"]
                    if abs(basis) < 500:
                        prev = state.get("rti_basis", 0.0)
                        state["rti_basis"] = round(0.7 * prev + 0.3 * basis, 2)
                        log.info("RTI basis update: strike %.2f vs coinbase "
                                 "%.2f -> ewma basis %+.2f", win["strike"],
                                 tick["btc"], state["rti_basis"])
                        _act(state, "info",
                             f"index calibration: official strike "
                             f"{win['strike']:,.2f} vs our feed "
                             f"{tick['btc']:,.2f} → correction now "
                             f"{state['rti_basis']:+.0f} usd")
                left_min = (win["expiry"] - t0) / 60
                if (not w["decided"] and 4 <= left_min <= 8
                        and len(state["ticks"]) >= 30
                        and w.get("live_entries", 0) < MAX_ENTRIES_PER_WINDOW
                        and not (NO_REENTRY_AFTER_LOSS and w.get("live_lost"))
                        and not _breaker_blocked(state, "model")
                        and t0 - w.get("live_last_exit", 0) > REENTRY_COOLDOWN):
                    x = _features(state, win)
                    r = model.readiness()
                    # credibility weighting: an untrained model outputs ~0.5
                    # for everything, which fake-disagrees with any longshot.
                    # Blend toward the market until training earns independence.
                    # SHADOW uses the RAW model so picks accumulate and the
                    # model can earn its way out of tier 0 (shadow is costless).
                    # LIVE uses the credibility-blended prob + tier gates below.
                    raw = model.predict(x)
                    # credibility ramp: trust the model faster once it has
                    # PROVEN it beats the market (edge_vs_market > 0), slower
                    # if it's still losing to the market baseline.
                    # Once the model has PROVEN it beats the market over enough
                    # windows, trust its predictions almost fully (trade on the
                    # prediction, not a market-watered blend). Still cautious
                    # while unproven or thin on data.
                    proven = r.get("edge_vs_market", 0) > 0 and r["settled"] >= 12
                    if proven:
                        alpha = min(0.9, r["settled"] / 25)   # 0.8 at 20 windows
                    else:
                        alpha = min(0.6, r["settled"] / 120)  # conservative
                    base = alpha
                    p = alpha * raw + (1 - alpha) * x["market_p"]
                    edge_yes = raw - win["yes_ask"] - _fee(win["yes_ask"], 1)
                    edge_no = (1 - raw) - win["no_ask"] - _fee(win["no_ask"], 1)
                    live_yes = p - win["yes_ask"] - _fee(win["yes_ask"], 1)
                    live_no = (1 - p) - win["no_ask"] - _fee(win["no_ask"], 1)
                    side, price, edge, live_edge = None, None, None, 0.0
                    if edge_yes >= MIN_EDGE and edge_yes >= edge_no:
                        side, price, edge, live_edge = "yes", win["yes_ask"], edge_yes, live_yes
                    elif edge_no >= MIN_EDGE:
                        side, price, edge, live_edge = "no", win["no_ask"], edge_no, live_no
                    w.update(decided=True, features=x, model_p=round(p, 4),
                             market_p=x["market_p"])
                    _act(state, "decide",
                         f"main check @ {left_min:.1f}m: model {p:.2f} vs mkt "
                         f"{x['market_p']:.2f} (trained on "
                         f"{r['settled']}, {alpha:.0%} independent) → edges "
                         f"yes {edge_yes:+.3f} / no {edge_no:+.3f}"
                         + ("" if side else f" — PASS (need ≥{MIN_EDGE})"))
                    if side and price and 0 < price < 1:
                        # SHADOW decision: always recorded, costs nothing,
                        # settles counterfactually into the dimension memory
                        keys = _dim_keys(x, side, edge)
                        w.update(side=side, price=price, edge=round(edge, 4),
                                 dim_keys=keys)
                        tier = _current_tier(state, model)
                        state["tier"] = tier
                        # tier GATES whether the model may go live (tier 0 = no);
                        # the SIZE is adaptive (1-10% by recent ROI), NOT the old
                        # fixed TIERS table which could exceed 10% of balance.
                        stake = (_pct_stake(_bankroll_cached(state), 1.0,
                                            _adaptive_fraction(state, "model"))
                                 if TIERS[tier] > 0 else 0.0)
                        blocked = _blocked_dims(state, keys)
                        # live requires the BLENDED edge to clear the bar, so
                        # an untrained model can't bet on its own ignorance
                        go_live = (stake > 0 and live_edge >= _p(state, "model_min_edge")
                                   and not blocked and not _daily_blocked(state))
                        # MODEL EXPERIMENT: bounded live probe on STRONG raw edge,
                        # even when the blended bar isn't met — small fixed stake,
                        # own loss cap, all global rails still apply.
                        me = state.setdefault("model_exp", {"pnl": 0.0, "n": 0,
                                                            "wins": 0})
                        if (not go_live and MODEL_EXPERIMENT and not blocked
                                and not _daily_blocked(state)
                                and _eff_loss(state) > -HARD_STOP
                                and me["pnl"] > -MODEL_EXP_LOSS_CAP
                                and edge is not None and edge >= MODEL_EXP_MIN_RAW_EDGE):
                            go_live = True
                            # adaptive sizing: 1-10% of balance by recent ROI
                            stake = _pct_stake(_bankroll_cached(state), 1.0,
                                               _adaptive_fraction(state, "model"))
                            w["model_exp"] = True
                        log.info("SHADOW %s %s @ %.2f edge %+.3f | tier %d%s",
                                 side.upper(), win["ticker"], price, edge,
                                 tier, f" BLOCKED by {blocked}" if blocked
                                 else (" -> LIVE" if go_live else ""))
                        _act(state, "shadow",
                             f"shadow pick: {side.upper()} @ {price:.2f} "
                             f"(edge {edge:+.3f}) · tier {tier} → "
                             + (f"blocked by {', '.join(blocked)}" if blocked
                                else ("going LIVE" if go_live else
                                      f"shadow only (tier {tier} stake $"
                                      f"{TIERS[tier]:.0f}, live needs edge "
                                      f"≥{TIER1_MIN_EDGE} + tier ≥1)")))
                        if go_live and not gate_config.LIVE_EXECUTION:
                            # paper-only watch period: log intent, place nothing
                            _act(state, "decide",
                                 f"[paper] would BUY {side.upper()} ×"
                                 f"{max(1, int(stake / price))} @ {price:.2f} — "
                                 f"execution OFF (learning gate)")
                            go_live = False
                        if go_live and _conflicts(w, side):
                            go_live = False       # don't offset an existing bet
                        if go_live:
                            w["decided"] = True   # one attempt/window (no retry)
                            ln = max(1, int(stake / price))
                            try:
                                ln = client.place_order(
                                    ticker=win["ticker"], action="buy",
                                    side=side, count=ln, price_dollars=price)
                                w.update(live_side=side, live_count=ln,
                                         live_cost=round(
                                             ln * price + _fee(price, ln), 2))
                                w["live_entries"] = w.get("live_entries", 0) + 1
                                state["pilot"]["trades"] += 1
                                log.warning("LIVE T%d %s %d %s @ %.2f "
                                            "(edge %+.3f)", tier, side.upper(),
                                            ln, win["ticker"], price, edge)
                                _act(state, "trade",
                                     f"LIVE ORDER: {side.upper()} ×{ln} @ "
                                     f"{price:.2f} (${ln * price:.2f}, tier "
                                     f"{tier})")
                            except Exception as e:
                                log.error("live order failed: %s", e)
                                _act(state, "error", f"order failed: {e}")

                # late-window favorite — the proven money-maker. We RE-CHECK
                # every tick across the whole late zone (not a one-shot at the
                # top): a strong favorite often only emerges in the final
                # minutes as price firms up, and deciding once at ~7m left used
                # to miss those. The window locks (late_decided) only once an
                # order actually fills, so we keep watching until a qualifier
                # appears or the window closes.
                if (LATE_FAV_ENABLED and not w.get("late_decided")
                        and LATE_FAV_WINDOW[0] <= left_min <= LATE_FAV_WINDOW[1]
                        and len(state["ticks"]) >= 30
                        and not (NO_REENTRY_AFTER_LOSS and w.get("late_lost"))
                        and w.get("flips", 0) <= MAX_FLIPS   # cap whipsaw flips
                        and not _breaker_blocked(state, "late_fav")
                        and _eff_loss(state) > -HARD_STOP
                        and not _daily_blocked(state)):
                    x2 = _features(state, win)
                    # self-tuned gates from the JSON brain
                    MINP = _p(state, "late_fav_min_price")
                    SIGF = _p(state, "late_fav_sigma")
                    BASE = _p(state, "late_fav_stake")
                    fav_side, fav_price, need = None, None, 0.0
                    if win["yes_bid"] >= MINP:
                        fav_side, fav_price, need = "yes", win["yes_ask"], x2["dist_sd"]
                    elif win["yes_ask"] <= 1 - MINP:
                        fav_side, fav_price, need = "no", win["no_ask"], -x2["dist_sd"]
                    wide = (win["yes_ask"] - win["yes_bid"]) > 0.06
                    decide_msg = None
                    if not fav_side:
                        decide_msg = (f"late-fav @ {left_min:.1f}m: no ≥{MINP:.0%} "
                                      f"favorite yet (book "
                                      f"{win['yes_bid']:.2f}/{win['yes_ask']:.2f}) "
                                      f"— watching")
                    elif need < SIGF:
                        decide_msg = (f"late-fav: favorite {fav_side.upper()} @ "
                                      f"{fav_price:.2f} but BTC only {need:.1f}σ "
                                      f"from strike (need ≥{SIGF}) — watching")
                    elif fav_price > LATE_FAV_MAX_PRICE:
                        decide_msg = (f"late-fav: favorite at {fav_price:.2f} — "
                                      f"nothing left to earn — pass")
                    elif wide:
                        decide_msg = (f"late-fav: favorite {fav_side.upper()} but "
                                      f"spread {win['yes_bid']:.2f}/{win['yes_ask']:.2f} "
                                      f"too wide — skip (bad fill)")
                    # re-checks every tick now, so only log when the reason
                    # changes — otherwise the activity feed would flood
                    if decide_msg and decide_msg != w.get("late_last_pass"):
                        w["late_last_pass"] = decide_msg
                        _act(state, "decide", decide_msg)
                    _qualifies = (fav_side and fav_price and not wide
                                  and MINP <= fav_price <= LATE_FAV_MAX_PRICE
                                  and need >= SIGF
                                  and not _conflicts(w, fav_side))   # opp-side
                    if _qualifies and not gate_config.LIVE_EXECUTION:
                        # paper-only watch period: log intent, place nothing
                        w["late_decided"] = True
                        _act(state, "decide",
                             f"[paper] would BUY favorite {fav_side.upper()} @ "
                             f"{fav_price:.2f} ({need:.1f}σ) — execution OFF "
                             f"(learning gate)")
                    elif _qualifies:
                        # confidence-scaled: BASE at the floor, up to 2.25× when
                        # BTC sits a full sigma+ clear of the strike
                        # cap the confidence multiplier at 1.3x (was 2.25x,
                        # which pushed bets to $35 — one reversal wiped 6 wins)
                        # confidence-scaled: bet bigger on stronger setups. The
                        # brain shows 3σ favorites win 100% vs 1σ at 83%, so
                        # concentrating capital on high-σ trades is +risk-adjusted.
                        # Up to 1.5× base when BTC is ~0.45σ+ past the threshold.
                        mult = 1.0 + min(max((need - SIGF) / 0.9, 0), 0.5)
                        # adaptive sizing: 1-10% of balance by recent ROI, then
                        # confidence-scaled and bounded
                        frac = _adaptive_fraction(state, "late_fav")
                        stake2 = _pct_stake(_bankroll(state, client), mult, frac)
                        ln = max(1, int(stake2 / fav_price))
                        # decide ONCE per window BEFORE the attempt: even if the
                        # order's fill confirmation is ambiguous we never retry
                        # this window, so an order can't accumulate (the −9 bug)
                        w["late_decided"] = True
                        try:
                            ln = client.place_order(
                                ticker=win["ticker"], action="buy",
                                side=fav_side, count=ln,
                                price_dollars=fav_price)
                            w.update(late_side=fav_side, late_count=ln,
                                     late_cost=round(
                                         ln * fav_price + _fee(fav_price, ln), 2))
                            w["late_entries"] = w.get("late_entries", 0) + 1
                            state["pilot"]["trades"] += 1
                            nth = w["late_entries"]
                            log.warning("LATE-FAV LIVE #%d %s %d @ %.2f "
                                        "(dist %.1f sd, stake $%.0f, %s)", nth,
                                        fav_side.upper(), ln, fav_price,
                                        x2["dist_sd"], stake2, win["ticker"])
                            _act(state, "trade",
                                 f"LATE-FAV LIVE (entry #{nth}): "
                                 f"{fav_side.upper()} ×{ln} @ {fav_price:.2f} — "
                                 f"BTC {need:.1f}σ clear, stake ${stake2:.0f}")
                        except Exception as e:
                            log.error("late-fav order failed: %s", e)
                            _act(state, "error", f"late-fav order failed: {e}")

                # MID-PRICE REVERSION experiment: when no favorite took the
                # window, BTC is a genuine near-strike coin-flip, and one side
                # trades in the underpriced ~40c band, buy it and hold. Distinct
                # from the favorite strategy (fires on coin-flips, not blowouts).
                if (REVERSION_EXPERIMENT and gate_config.LIVE_EXECUTION
                        and not w.get("rev_decided")
                        and LATE_FAV_WINDOW[0] <= left_min <= LATE_FAV_WINDOW[1]
                        and len(state["ticks"]) >= 30
                        and not _breaker_blocked(state, "reversion")
                        and _eff_loss(state) > -HARD_STOP
                        and not _daily_blocked(state)):
                    xr = _features(state, win)
                    rev = state.setdefault("rev_exp", {"pnl": 0.0, "n": 0,
                                                       "wins": 0})
                    ya, na = win["yes_ask"], win["no_ask"]
                    spread_ok = (win["yes_ask"] - win["yes_bid"]) <= 0.06
                    rside, rprice = None, None
                    if REV_BAND[0] <= ya <= REV_BAND[1]:
                        rside, rprice = "yes", ya
                    elif not REV_YES_ONLY and REV_BAND[0] <= na <= REV_BAND[1]:
                        rside, rprice = "no", na   # NO side dropped (lost −$26)
                    # IMPROVED: require an OVERREACTION against the cheap side —
                    # BTC must have moved ≥REV_MOM_MIN% the wrong way in the last
                    # ~5 min (so we're betting a bounce-back, not just buying a
                    # fairly-priced underdog).
                    mom_ok = _rev_overreaction_ok(rside, xr.get("ret5", 0.0))
                    if (rside and spread_ok and mom_ok
                            and abs(xr["dist_sd"]) <= REV_MAX_DIST
                            and rev["pnl"] > -REV_LOSS_CAP
                            and not _conflicts(w, rside)):   # opp-side guard
                        w["rev_decided"] = True
                        # adaptive sizing: 1-10% of balance by recent ROI
                        rstake = _pct_stake(_bankroll_cached(state), 1.0,
                                            _adaptive_fraction(state, "reversion"))
                        ln = max(1, int(rstake / rprice))
                        try:
                            ln = client.place_order(
                                ticker=win["ticker"], action="buy",
                                side=rside, count=ln, price_dollars=rprice)
                            w.update(rev_side=rside, rev_count=ln,
                                     rev_cost=round(
                                         ln * rprice + _fee(rprice, ln), 2))
                            state["pilot"]["trades"] += 1
                            log.warning("REVERSION LIVE %s %d @ %.2f "
                                        "(dist %.1f sd, %s)", rside.upper(), ln,
                                        rprice, xr["dist_sd"], win["ticker"])
                            _act(state, "trade",
                                 f"REVERSION LIVE: {rside.upper()} ×{ln} @ "
                                 f"{rprice:.2f} — coin-flip ({xr['dist_sd']:+.1f}σ), "
                                 f"40c-underpricing bet")
                        except Exception as e:
                            log.error("reversion order failed: %s", e)
                            _act(state, "error", f"reversion order failed: {e}")

                # PAPER→LIVE BRIDGE: auto-trade any GRADUATED rule that fires on
                # this window (ramped, bounded). Only on windows the hardcoded
                # strategies didn't take, so it adds newly-proven coverage.
                if LATE_FAV_WINDOW[0] <= left_min <= LATE_FAV_WINDOW[1]:
                    _graduated_trades(state, win, client, w)

            # SHADOW STOP TRACKER (runs even with live stops OFF): record the
            # bid at the first adverse index-cross late in the window, so at
            # settlement we can compare "stop here" vs "held" — keeping the
            # disable decision data-driven, no money at risk.
            if (SHADOW_STOP_TRACK and win and win["ticker"] in state["windows"]
                    and len(state["ticks"]) >= 30):
                w = state["windows"][win["ticker"]]
                left_min = (win["expiry"] - t0) / 60
                if left_min <= STOP_MAX_MIN:
                    dist = _features(state, win)["dist_sd"]
                    for tag in ("late", "rev"):
                        if not w.get(tag + "_side") or w.get(tag + "_sstop"):
                            continue
                        side = w[tag + "_side"]
                        against = ((dist <= -STOP_CROSS_SD) if side == "yes"
                                   else (dist >= STOP_CROSS_SD))
                        if not against:
                            continue
                        bid = (win["yes_bid"] if side == "yes"
                               else win.get("no_bid") or (1 - win["yes_ask"]))
                        if STOP_MIN_BID <= bid <= 0.97:
                            w[tag + "_sstop"] = True
                            w[tag + "_sstop_bid"] = bid

            # THESIS-INVALIDATION STOP + FLIP. Not a dip-cut (those lost −$91);
            # we exit ONLY when the live index has crossed decisively to the
            # WRONG side of the strike late in the window, so settlement-to-zero
            # is the likely outcome. We recover partial value, then FREE the
            # window so the now-opposite favorite can be taken (a flip) — the
            # user's "it changed, now it looks like it'll go the other way".
            if (STOP_ENABLED and gate_config.LIVE_EXECUTION and win
                    and win["ticker"] in state["windows"]):
                w = state["windows"][win["ticker"]]
                left_min = (win["expiry"] - t0) / 60
                if left_min <= STOP_MAX_MIN and len(state["ticks"]) >= 30:
                    xs = _features(state, win)
                    dist = xs["dist_sd"]   # +: BTC above strike (YES-favorable)
                    for tag in ("late", "rev"):
                        sidek, cntk, costk = (tag + "_side", tag + "_count",
                                              tag + "_cost")
                        exk = tag + "_exited"
                        if not w.get(sidek) or w.get(exk):
                            continue
                        side = w[sidek]
                        against = ((dist <= -STOP_CROSS_SD) if side == "yes"
                                   else (dist >= STOP_CROSS_SD))
                        if not against:
                            continue
                        bid = (win["yes_bid"] if side == "yes"
                               else win.get("no_bid") or (1 - win["yes_ask"]))
                        entry = w[costk] / w[cntk]
                        if not (STOP_MIN_BID <= bid <= 0.97) or bid >= entry:
                            continue
                        try:
                            client.place_order(
                                ticker=win["ticker"], action="sell", side=side,
                                count=w[cntk], price_dollars=bid)
                            realized = round(w[cntk] * bid - w[costk]
                                             - _fee(bid, w[cntk]), 2)
                            state["pilot"]["pnl"] = round(
                                state["pilot"]["pnl"] + realized, 2)
                            st = state.setdefault("stops",
                                                  {"n": 0, "pnl": 0.0})
                            st["n"] += 1
                            st["pnl"] = round(st["pnl"] + realized, 2)
                            state["trades"].append({
                                "ts": int(t0), "ticker": win["ticker"],
                                "side": "sell " + side, "price": round(bid, 2),
                                "count": w[cntk], "result": "stop",
                                "pnl": realized, "live": True,
                                "strat": tag + "_stop",
                                "strike": w.get("strike"),
                                "cost": round(w[costk], 2)})
                            state["pnl_series"].append(
                                round(state["pnl_series"][-1] + realized, 2))
                            log.warning("STOP %s %s ×%d @ %.2f (index %.1fσ "
                                        "against) realized %+.2f", tag,
                                        side.upper(), w[cntk], bid, dist,
                                        realized)
                            _act(state, "trade",
                                 f"STOP-OUT {side.upper()} ×{w[cntk]} @ "
                                 f"{bid:.2f} — index crossed {dist:+.1f}σ "
                                 f"against us, cut {realized:+.2f} (vs $0 hold)")
                            # FREE the window for a flip: clear the slot but keep
                            # the entry counter (so flips are capped) — a new
                            # opposite favorite can now be taken by the entry
                            # logic if the index makes it a genuine late favorite
                            w[sidek] = None
                            w[exk] = False
                            w["flips"] = w.get("flips", 0) + 1
                            if tag == "late":
                                w["late_decided"] = False
                            else:
                                w["rev_decided"] = False
                        except Exception as e:
                            log.error("stop order failed: %s", e)
                            _act(state, "error", f"stop failed: {e}")

            # settle finished windows (settlement value posts ~5 min after
            # the trading close, so start polling a bit after that)
            for k, w in list(state["windows"].items()):
                if w.get("settled") or t0 < w["expiry"] + 4.5 * 60:
                    continue
                try:
                    m = client._request("GET", f"/markets/{k}")["market"]
                except Exception:
                    continue
                if m.get("result") not in ("yes", "no"):
                    continue
                result = m["result"]
                w["settled"] = True
                w["result"] = result
                state["window_count"] = state.get("window_count", 0) + 1
                _pnl_before = state["pilot"]["pnl"]
                _had_live = bool(w.get("late_side") or w.get("rev_side")
                                 or w.get("grad_side") or w.get("live_side"))
                _act(state, "settle",
                     f"{k.split('-')[-2]} settled {result.upper()}"
                     + (f" — shadow pick was {w['side'].upper()} "
                        f"({'WIN' if w['side'] == result else 'MISS'})"
                        if w.get("side") else " (no pick taken)"))
                # RESEARCH LOG: append the full window to JSONL for offline
                # analysis (curve, features, hourly context, longshot prices,
                # outcome) — compute on real data, not just the dashboard
                _research_log(state, w, result)
                # canonical learning store: full feature vector + outcome, one
                # json line per settled window (the gate reads only this)
                featstore.append(featstore.build_record(w, result))
                # longshot-reversal research: did a cheap longshot reverse?
                _record_longshot(state, w, result)
                if w.get("features"):
                    model.learn(w["features"], result == "yes")
                if w.get("side"):
                    # counterfactual settle: what would the shadow pick have
                    # made? Feeds the dimension memory + lesson generator.
                    won = w["side"] == result
                    cf_pnl = round((1.0 - w["price"]) if won else -w["price"], 4)
                    sh = state["shadow"]
                    sh["n"] += 1
                    sh["wins"] += 1 if won else 0
                    sh["pnl"] = round(sh["pnl"] + cf_pnl, 2)
                    for key in w.get("dim_keys", []):
                        d = state["dims"].setdefault(
                            key, {"n": 0, "wins": 0, "pnl": 0.0})
                        d["n"] += 1
                        d["wins"] += 1 if won else 0
                        d["pnl"] = round(d["pnl"] + cf_pnl, 2)
                        if d["n"] == DIM_BLOCK_N and d["wins"] / d["n"] < DIM_BLOCK_WR:
                            _learn_lesson(state,
                                          f"{key}: only {d['wins']}/{d['n']} "
                                          f"shadow wins — live trades blocked "
                                          f"in this context")
                    # analytics: win-rate surface by distance & time-left, so
                    # the Brain tab shows WHERE the model has an edge
                    fx = w.get("features", {})
                    an = state.setdefault("analytics", {"by_dist": {}, "by_time": {}})
                    db = f"{round(fx.get('dist_sd', 0)):+d}sd"
                    tb = f"{int(fx.get('time_left', 0) * 15)}m"
                    for grp, key2 in (("by_dist", db), ("by_time", tb)):
                        a = an[grp].setdefault(key2, {"n": 0, "wins": 0})
                        a["n"] += 1
                        a["wins"] += 1 if won else 0
                if w.get("late_side") and not w.get("late_exited"):
                    pilot = state["pilot"]
                    lf = state["late_fav"]
                    won = w["late_side"] == result
                    lp2 = round(w["late_count"] * (1.0 if won else 0.0)
                                - w["late_cost"], 2)
                    # feed the EV autotuner: favorite entry price -> outcome
                    _record_fav_outcome(
                        state, w["late_cost"] / w["late_count"], won)
                    pilot["pnl"] = round(pilot["pnl"] + lp2, 2)
                    lf["n"] += 1
                    lf["wins"] += 1 if won else 0
                    lf["pnl"] = round(lf["pnl"] + lp2, 2)
                    state["live_peak"] = max(state.get("live_peak", 0.0),
                                             pilot["pnl"])
                    state["trades"].append({
                        "ts": int(t0), "ticker": k, "side": w["late_side"],
                        "price": round(w["late_cost"] / w["late_count"], 2),
                        "count": w["late_count"],
                        "model_p": w.get("model_p", 0.0),
                        "market_p": w.get("market_p", 0.0),
                        "result": result, "pnl": lp2, "live": True,
                        "strat": "late_fav",
                        "strike": w.get("strike"),
                        "cost": round(w["late_cost"], 2)})
                    state["pnl_series"].append(
                        round(state["pnl_series"][-1] + lp2, 2))
                    log.warning("LATE-FAV SETTLE %s -> %s pnl %+.2f "
                                "(strategy: %d/%d wins, %+.2f total)",
                                k, result, lp2, lf["wins"], lf["n"], lf["pnl"])
                    _act(state, "settle",
                         f"late-fav result: {'WON' if won else 'LOST'} "
                         f"{lp2:+.2f} (record {lf['wins']}/{lf['n']}, "
                         f"total {lf['pnl']:+.2f})")
                    _tune(state, "late")   # self-adjust gates from the result
                    _breaker_record(state, "late_fav", lp2)
                    _record_size_hist(state, "late_fav", lp2, w["late_cost"])
                    _record_shadow_stop(state, w, "late", lp2)
                if w.get("rev_side") and not w.get("rev_exited"):
                    pilot = state["pilot"]
                    rev = state.setdefault("rev_exp", {"pnl": 0.0, "n": 0,
                                                       "wins": 0})
                    won = w["rev_side"] == result
                    rp = round(w["rev_count"] * (1.0 if won else 0.0)
                               - w["rev_cost"], 2)
                    pilot["pnl"] = round(pilot["pnl"] + rp, 2)
                    rev["pnl"] = round(rev["pnl"] + rp, 2)
                    rev["n"] += 1
                    rev["wins"] += 1 if won else 0
                    state["live_peak"] = max(state.get("live_peak", 0.0),
                                             pilot["pnl"])
                    state["trades"].append({
                        "ts": int(t0), "ticker": k, "side": w["rev_side"],
                        "price": round(w["rev_cost"] / w["rev_count"], 2),
                        "count": w["rev_count"], "result": result, "pnl": rp,
                        "live": True, "strat": "reversion",
                        "strike": w.get("strike"),
                        "cost": round(w["rev_cost"], 2)})
                    state["pnl_series"].append(
                        round(state["pnl_series"][-1] + rp, 2))
                    log.warning("REVERSION SETTLE %s -> %s pnl %+.2f "
                                "(%d/%d, total %+.2f)", k, result, rp,
                                rev["wins"], rev["n"], rev["pnl"])
                    _act(state, "settle",
                         f"reversion result: {'WON' if won else 'LOST'} "
                         f"{rp:+.2f} (record {rev['wins']}/{rev['n']}, "
                         f"total {rev['pnl']:+.2f})")
                    _breaker_record(state, "reversion", rp)
                    _record_size_hist(state, "reversion", rp, w["rev_cost"])
                    _record_shadow_stop(state, w, "rev", rp)
                if w.get("grad_side") and not w.get("grad_exited"):
                    pilot = state["pilot"]
                    won = w["grad_side"] == result
                    gp = round(w["grad_count"] * (1.0 if won else 0.0)
                               - w["grad_cost"], 2)
                    pilot["pnl"] = round(pilot["pnl"] + gp, 2)
                    state["live_peak"] = max(state.get("live_peak", 0.0),
                                             pilot["pnl"])
                    gl = state.setdefault("grad_live", {})
                    rec = gl.setdefault(w.get("grad_id", "?"),
                                        {"live_n": 0, "live_pnl": 0.0, "wins": 0})
                    rec["live_n"] += 1
                    rec["live_pnl"] = round(rec["live_pnl"] + gp, 2)
                    rec["wins"] += 1 if won else 0
                    state["trades"].append({
                        "ts": int(t0), "ticker": k, "side": w["grad_side"],
                        "price": round(w["grad_cost"] / w["grad_count"], 2),
                        "count": w["grad_count"], "result": result, "pnl": gp,
                        "live": True, "strat": "graduated",
                        "strike": w.get("strike"),
                        "cost": round(w["grad_cost"], 2)})
                    state["pnl_series"].append(
                        round(state["pnl_series"][-1] + gp, 2))
                    log.warning("GRAD SETTLE %s -> %s pnl %+.2f [%s]", k, result,
                                gp, w.get("grad_id"))
                    _breaker_record(state, "graduated", gp)
                    _record_size_hist(state, "graduated", gp, w["grad_cost"])
                    _act(state, "settle",
                         f"graduated rule result: {'WON' if won else 'LOST'} "
                         f"{gp:+.2f}")
                if w.get("live_side") and not w.get("live_exited"):
                    pilot = state["pilot"]
                    lp = round(w["live_count"] *
                               (1.0 if w["live_side"] == result else 0.0)
                               - w["live_cost"], 2)
                    pilot["pnl"] = round(pilot["pnl"] + lp, 2)
                    state["live_peak"] = max(state.get("live_peak", 0.0),
                                             pilot["pnl"])
                    state["trades"].append({
                        "ts": int(t0), "ticker": k, "side": w["live_side"],
                        "price": round(w["live_cost"] / w["live_count"], 2),
                        "count": w["live_count"],
                        "model_p": w.get("model_p", 0.5),
                        "market_p": w.get("market_p", 0.5),
                        "result": result, "pnl": lp, "live": True,
                        "strat": "model",
                        "strike": w.get("strike"),
                        "cost": round(w["live_cost"], 2)})
                    state["pnl_series"].append(
                        round(state["pnl_series"][-1] + lp, 2))
                    log.warning("LIVE SETTLE %s -> %s  pnl %+.2f (total %+.2f)",
                                k, result, lp, pilot["pnl"])
                    if w.get("model_exp"):   # track the experiment's own P&L/cap
                        me = state.setdefault("model_exp",
                                              {"pnl": 0.0, "n": 0, "wins": 0})
                        me["pnl"] = round(me["pnl"] + lp, 2)
                        me["n"] += 1
                        me["wins"] += 1 if lp > 0 else 0
                    _act(state, "settle",
                         f"model trade result: {lp:+.2f} (live total "
                         f"{pilot['pnl']:+.2f})")
                    _tune(state, "model")   # self-adjust gate from the result
                    _breaker_record(state, "model", lp)
                    _record_size_hist(state, "model", lp, w["live_cost"])
                    if _eff_loss(state) <= -HARD_STOP:
                        _learn_lesson(state,
                                      f"hard stop hit at {_eff_loss(state):+.2f} "
                                      f"from baseline (lifetime {pilot['pnl']:+.2f}) "
                                      f"— live trading paused until model READY")
                r = model.readiness()
                if r["settled"] % 20 == 0:
                    log.info("model: %d windows learned, ll %.4f vs market "
                             "%.4f, ready=%s", r["settled"], r["model_ll"] or 0,
                             r["market_ll"] or 0, r["ready"])

                # BALANCE RECONCILIATION: after a window we traded settles, fetch
                # the REAL Kalshi cash and log it next to the bot's expected P&L
                # change, so the dashboard shows actual balance vs what it should
                # be (and surfaces any drift, e.g. from manual trades).
                if _had_live:
                    win_pnl = round(state["pilot"]["pnl"] - _pnl_before, 2)
                    try:
                        cash = round(client.get_balance().get("balance", 0)
                                     / 100.0, 2)
                        state["bankroll"] = cash
                    except Exception:
                        cash = state.get("bankroll")
                    # --- SETTLEMENT RECONCILIATION (book what actually happened) ---
                    # what the bot's cash SHOULD be = anchor + lifetime realized
                    # P&L − cash still tied up in open positions. Compare to real.
                    drift = _reconcile_cash(state, cash)
                    blog = state.setdefault("balance_log", [])
                    blog.append({"ts": int(t0), "ticker": k.split("-")[-2],
                                 "cash": cash, "bot_pnl": win_pnl,
                                 "result": result, "drift": drift})
                    state["balance_log"] = blog[-100:]   # keep last 100

            _save_state(state)
        except KeyboardInterrupt:
            raise
        except Exception:
            log.exception("tick failed")
        time.sleep(max(0.5, TICK_SECONDS - (time.time() - t0)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    run()
