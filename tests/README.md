# Tests

Dependency-free, assert-based test suite for the crypto15 trading engine
(pytest is intentionally not required).

## Run

```bash
./.venv/bin/python tests/test_engine.py
```

Exit code 0 = all green; 1 = something failed (and the failing checks are
printed). Must be green before any deploy.

## Rule (user, 2026-06-24)

For ANY new implementation in this project: add test cases here covering the
normal path **and** the edge cases, run the suite, confirm green, *then* deploy.
Live-money bugs that slipped through before (the circuit-breaker streak bug, the
opposite-side netting bug, phantom positions) all lacked test coverage.

## Current coverage

- **fee model** `_fee` — near 0/1, mid, scaling, rounding-to-nearest
- **circuit breaker** — streak accumulation, reset-on-win, trip on consecutive
  losses, cooldown expiry, profit-buffer-does-not-absorb-streak (the user-caught
  bug), per-strategy independence
- **`_conflicts`** — opposite-side blocked, same-side stack allowed, multi-position
- **`_open_position_cost`** — sums unsettled, excludes settled
- **candidate logic** — `window_view`, `fires`, fee-aware `net_pnl`, bad-record
  rejection
- **the gate** — efficient-market-graduates-nothing (the core statistical guard),
  Benjamini-Hochberg correction bounds
