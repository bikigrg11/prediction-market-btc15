"""Single-instance lock — refuse to start a second copy of a service.

A duplicate trading engine would place duplicate real orders; a duplicate UI
would fight over the port (the stale-page bug we hit). Each service grabs an
exclusive file lock at startup; if another holder exists, we exit immediately
instead of running alongside it.
"""
from __future__ import annotations

import atexit
import fcntl
import os
import sys

from .config import DATA_DIR

_held = []


def acquire(name: str) -> None:
    """Exit the process if another instance of `name` is already running."""
    lock_dir = DATA_DIR / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    path = lock_dir / f"{name}.lock"
    fh = open(path, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.stderr.write(
            f"[singleton] another '{name}' is already running — exiting.\n")
        sys.exit(0)
    fh.write(str(os.getpid()))
    fh.flush()
    _held.append(fh)
    atexit.register(lambda: (_release(fh, path)))


def _release(fh, path):
    try:
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()
        path.unlink(missing_ok=True)
    except Exception:
        pass
