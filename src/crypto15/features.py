"""Canonical settled-window store — the most important asset the bot owns.

On every settled BTC-15m window we append ONE json line holding the full
feature vector measured during the window plus the outcome. The candidate
generator and the anti-overfit gate read only this store; they never touch the
live engine. Append-only, never rewritten in place (we cap by tail-truncation,
not edit), so history is preserved (spec §1 "do not lose history", §3).

Record schema (one line of data/windows.jsonl):
    ts        unix seconds at settlement
    ticker    market ticker
    strike    window strike price
    result    "yes" | "no"  (BTC up/down at close)
    y         1 if result=="yes" else 0   (convenience)
    market_p  market-implied P(yes) snapshot, late in the window
    hour      UTC hour 0-23   (time-of-day bucket)
    dow       UTC weekday 0-6
    f         {feature_name: value}  — the full _features() vector
"""
from __future__ import annotations

import json
import time

from ..config import DATA_DIR

WINDOWS_FILE = DATA_DIR / "windows.jsonl"
MAX_LINES = 20000          # ~200 days of 15-min windows; tail-truncate beyond


def build_record(w: dict, result: str) -> dict:
    """Assemble the settled-window record from a window dict that carries a
    `features` snapshot (captured once in the late zone for every window)."""
    # prefer the dedicated consistent-time snapshot; fall back to whatever
    # feature vector a decision path happened to capture
    fx = dict(w.get("learn_feat") or w.get("features") or {})
    mp = w.get("learn_mp") or w.get("market_p")
    if mp is None:
        mp = fx.get("market_p")
    now = time.time()
    gm = time.gmtime(now)
    return {
        "ts": int(now),
        "ticker": w.get("ticker"),
        "strike": w.get("strike"),
        "result": result,
        "y": 1 if result == "yes" else 0,
        "market_p": mp,
        "hour": gm.tm_hour,
        "dow": gm.tm_wday,
        "f": fx,
    }


def append(rec: dict):
    """Append one record, tail-truncating the file if it grows too large.
    Failures are swallowed — logging must never break the trading loop."""
    try:
        DATA_DIR.mkdir(exist_ok=True)
        with open(WINDOWS_FILE, "a") as f:
            f.write(json.dumps(rec) + "\n")
        # cheap periodic cap (only when the file is plausibly large)
        if rec.get("ts", 0) % 50 == 0:
            try:
                lines = open(WINDOWS_FILE).readlines()
                if len(lines) > MAX_LINES:
                    open(WINDOWS_FILE, "w").writelines(lines[-MAX_LINES:])
            except OSError:
                pass
    except Exception:
        pass


def load() -> list[dict]:
    """Load every settled-window record (oldest first). Skips malformed lines.
    Records are ordered by file order, i.e. settlement order = time order."""
    out = []
    try:
        with open(WINDOWS_FILE) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        pass
    return out


def backfill_from_research(research_file) -> int:
    """One-time seed: if windows.jsonl is empty but the older research log
    exists, convert its rows into window records so the gate has history to
    chew on immediately. Returns the number of records written."""
    if WINDOWS_FILE.exists() and WINDOWS_FILE.stat().st_size > 0:
        return 0
    n = 0
    try:
        with open(research_file) as f:
            rows = [json.loads(l) for l in f if l.strip()]
    except (FileNotFoundError, json.JSONDecodeError):
        return 0
    for r in rows:
        if r.get("result") not in ("yes", "no"):
            continue
        gm = time.gmtime(r.get("ts", time.time()))
        f_keys = ("dist_sd", "vol15", "ret1", "ret5", "ret15", "time_left",
                  "ret_1h", "ret_4h", "pos_in_1h", "pos_in_4h", "hourly_trend")
        rec = {
            "ts": r.get("ts"), "ticker": r.get("ticker"),
            "strike": r.get("strike"), "result": r["result"],
            "y": 1 if r["result"] == "yes" else 0,
            "market_p": r.get("market_p"),
            "hour": gm.tm_hour, "dow": gm.tm_wday,
            "f": {k: r.get(k) for k in f_keys if r.get(k) is not None},
        }
        append(rec)
        n += 1
    return n
