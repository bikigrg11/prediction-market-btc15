"""The self-improving loop (spec §7) — paper-only orchestration.

    python -m src.crypto15.learn replay     # one-shot: judge candidates on a
                                            # train/test holdout of existing
                                            # history (immediate insight)
    python -m src.crypto15.learn nightly    # daemon: each day ingest new
                                            # windows, generate, gate, report

The genuine learning here is SELECTION PRESSURE: every cycle manufactures
hypotheses and the gate kills the ones that don't survive out-of-sample. If the
market has no exploitable edge at our fees, the correct behaviour is to graduate
NOTHING and trade NOTHING — that is the system working, not failing.

Real money never moves from this module. Execution stays off until
gate_config.LIVE_EXECUTION is True AND a candidate is GRADUATED.
"""
from __future__ import annotations

import json
import logging
import sys
import time

from ..config import DATA_DIR
from . import brain
from . import candidates as C
from . import features as F
from . import gate as Gate
from . import gate_config as G

log = logging.getLogger("crypto15.learn")
REPORT_FILE = DATA_DIR / "gate_report.json"
RESEARCH_LOG = DATA_DIR / "window_research.jsonl"
TRAIN_FRAC = 0.6              # holdout split for the one-shot replay


def _views() -> list[dict]:
    """Load all settled windows (seeding from the research log if needed) and
    derive gate-ready views, oldest first."""
    if not F.WINDOWS_FILE.exists() or F.WINDOWS_FILE.stat().st_size == 0:
        n = F.backfill_from_research(RESEARCH_LOG)
        if n:
            log.info("seeded windows store with %d records from research log", n)
    recs = F.load()
    views = [v for v in (C.window_view(r) for r in recs) if v]
    views.sort(key=lambda v: v["ts"])
    return views


def _format(summary: dict, reg: dict, n_views: int, mode: str) -> str:
    L = [f"=== GATE REPORT ({mode}) {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} ===",
         f"settled windows in store : {n_views}",
         f"candidates registered    : {summary['n_candidates']}",
         f"  eligible (>= {G.MIN_OOS_WINDOWS} OOS)   : {summary['n_eligible']}",
         f"  passed edge+stability  : {summary['n_passed_123']}",
         f"  significant (FDR/Bonf) : {summary['n_significant']}",
         f"  GRADUATED (tradeable)  : {summary['graduated_total']}",
         f"  promoted this run      : {summary['promoted'] or '—'}",
         f"  retired this run       : {summary['retired'] or '—'}",
         f"execution                : {'LIVE' if G.LIVE_EXECUTION else 'OFF (paper-only)'}"]
    # top candidates by out-of-sample edge, graduated or not, for visibility
    ms = summary.get("metrics", {})
    ranked = sorted(
        ((cid, m) for cid, m in ms.items() if m.get("n_fired", 0) > 0),
        key=lambda kv: kv[1].get("edge", -9), reverse=True)[:8]
    if ranked:
        L.append("top candidates by OOS edge (net $/contract vs blind-favorite):")
        for cid, m in ranked:
            cand = reg["candidates"].get(cid, {})
            L.append(
                f"  [{cand.get('state','?')[:4]}] edge {m.get('edge',0):+.4f} "
                f"mean {m.get('mean_pnl',0):+.4f} n={m.get('n_fired',0)} "
                f"p={m.get('pval',1):.3f} blocks={m.get('stable_blocks',0)}/"
                f"{G.N_STABLE_BLOCKS} — {cand.get('hypothesis','')[:48]}")
    if summary['graduated_total'] == 0:
        L.append("→ Nothing graduated. With no proven fee-aware edge, sitting in "
                 "cash is the correct outcome.")
    return "\n".join(L)


def _write_report(text: str, summary: dict):
    try:
        DATA_DIR.mkdir(exist_ok=True)
        with open(REPORT_FILE, "w") as f:
            json.dump({"ts": int(time.time()), "text": text,
                       "summary": {k: v for k, v in summary.items()
                                   if k != "metrics"}}, f, indent=1)
    except Exception as e:
        log.debug("report write: %s", e)


def replay() -> str:
    """One-shot holdout backtest over existing history: generate candidates from
    the older TRAIN_FRAC of windows, judge them out-of-sample on the rest."""
    views = _views()
    if len(views) < 40:
        return (f"Only {len(views)} settled windows in the store — need more "
                f"history before the gate can say anything. It will accrue as "
                f"windows settle.")
    split_i = int(len(views) * TRAIN_FRAC)
    split_ts = views[split_i]["ts"]
    train = views[:split_i]
    proposals = C.generate(train)
    reg = C.load_registry()
    # register with the split timestamp so the test portion is genuine OOS
    added = C.register_new(reg, proposals, created_ts=split_ts)
    log.info("replay: %d candidates (%d new), train=%d test=%d",
             len(proposals), added, len(train), len(views) - split_i)
    summary = Gate.run_gate(reg, views)
    C.save_registry(reg)
    brain.analyze()   # refresh insights from the same history
    text = _format(summary, reg, len(views), "replay holdout")
    _write_report(text, summary)
    return text


def nightly_cycle() -> str:
    """One daily cycle: ingest, generate fresh-clock candidates, gate, report."""
    views = _views()
    reg = C.load_registry()
    if len(views) >= 40:
        # generate from a recent train slice; fresh clock = pure forward OOS
        proposals = C.generate(views[-max(200, len(views) // 2):])
        C.register_new(reg, proposals, created_ts=int(time.time()))
    summary = Gate.run_gate(reg, views)
    C.save_registry(reg)
    brain.analyze()   # refresh insights from the latest history
    text = _format(summary, reg, len(views), "nightly")
    _write_report(text, summary)
    return text


def nightly_loop():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(message)s")
    log.info("learning loop started (paper-only; execution=%s)",
             "LIVE" if G.LIVE_EXECUTION else "OFF")
    while True:
        try:
            print(nightly_cycle(), flush=True)
        except Exception:
            log.exception("nightly cycle failed")
        time.sleep(24 * 3600)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "replay"
    if mode == "nightly":
        nightly_loop()
    else:
        print(replay())
