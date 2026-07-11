"""Process supervisor for the CRYPTO trading app — keeps the BTC 15-minute
lab and its dashboard alive, restarting on crash with capped backoff.

This app trades ONLY Kalshi's crypto markets (currently KXBTC15M). The sports /
World Cup desk is a separate application (../sports-desk) and is not run here.

    python -m src.supervisor              # paper
    python -m src.supervisor --live       # live (crypto engine trades real $)

Single-instance locks inside each service make accidental double-starts safe.
"""
from __future__ import annotations

import signal
import subprocess
import sys
import time

PY = sys.executable

# The crypto engine handles its own LIVE/paper gating via tier graduation and
# the hard stop; the --live flag is accepted for parity with the entrypoint.
SERVICES = {
    "crypto15":     [PY, "-u", "-m", "src.crypto15.engine"],
    "crypto15-ui":  [PY, "-u", "-m", "src.crypto15.ui"],
    # self-learning gate, paper-only: generates candidate signals nightly and
    # runs the anti-overfit gate. Places NO orders (execution stays off until
    # gate_config.LIVE_EXECUTION and a candidate graduates).
    "crypto15-learn": [PY, "-u", "-m", "src.crypto15.learn", "nightly"],
    # multi-horizon BTC direction forecaster (1h/4h/24h), paper research only —
    # measures whether longer horizons are predictable before any trading.
    "crypto15-horizons": [PY, "-u", "-m", "src.crypto15.horizons"],
}

MAX_BACKOFF = 60
_procs: dict[str, subprocess.Popen] = {}
_backoff: dict[str, float] = {}
_running = True


def _log(msg: str):
    print(f"[supervisor {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _start(name: str, cmd: list):
    _procs[name] = subprocess.Popen(cmd)
    _log(f"started {name} (pid {_procs[name].pid})")


def _shutdown(*_):
    global _running
    _running = False
    _log("shutting down children…")
    for name, p in _procs.items():
        if p.poll() is None:
            p.terminate()
    for p in _procs.values():
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
    sys.exit(0)


def main():
    live = "--live" in sys.argv
    services = dict(SERVICES)
    _log(f"supervising {len(services)} crypto services "
         f"({'LIVE' if live else 'paper'})")

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    for name, cmd in services.items():
        _start(name, cmd)
        _backoff[name] = 1.0

    while _running:
        time.sleep(3)
        for name, cmd in services.items():
            p = _procs.get(name)
            if p and p.poll() is not None:
                code = p.returncode
                wait = min(_backoff[name], MAX_BACKOFF)
                _log(f"{name} exited (code {code}); restart in {wait:.0f}s")
                time.sleep(wait)
                _backoff[name] = min(_backoff[name] * 2, MAX_BACKOFF)
                _start(name, cmd)
            elif p and _backoff[name] > 1.0:
                _backoff[name] = max(1.0, _backoff[name] * 0.9)


if __name__ == "__main__":
    main()
