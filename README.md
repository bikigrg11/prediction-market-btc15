# Kalshi BTC 15-Minute Trading Bot

A self-learning, fee-aware auto-trader for **Kalshi's 15-minute Bitcoin
up/down markets** (`KXBTC15M`). It watches each 15-min window, decides whether
a fee-adjusted edge exists, places real orders, and holds them to settlement —
while continuously learning which patterns actually work and sizing itself by
recent performance. Runs 24/7 on Fly.io with a live web dashboard.

> **Honest status (kept current):** across weeks of live trading the bot's own
> auto-strategies are **net-negative** — the 15-min BTC market is close to
> efficient, so predictive edges are thin and fragile. The account's gains have
> come from the operator's *manual* trades. The value here is the engineering
> (a disciplined, self-protecting, fully-tested trading system), not a proven
> money printer. Every aggressive config has lost; the safety rails are what
> keep it bounded. Trade with money you can lose.

---

## What it trades

- **Market:** Kalshi `KXBTC15M` — binary "will BTC be up in the next 15 min?"
  contracts (YES/NO), settled on the CF Benchmarks BTC index.
- **Data (both from Kalshi):**
  - **Price/index** — Kalshi's public settlement-index feed
    (`kalshi-public-docs.s3.amazonaws.com/external/crypto/btc_current.json`),
    second-by-second, the exact value the market settles on.
  - **Contract prices** — the live YES/NO order book via Kalshi's V2 API
    (`api.elections.kalshi.com/trade-api/v2`).
  - Coinbase (spot fallback) + Yahoo (SPY/QQQ context) are secondary only.
- **Fee model (verified):** `round_to_nearest_cent(0.07 × contracts × p × (1−p))`.
  Every strategy only trades when the edge clears this.

## The four strategies

All hold to **settlement** (no early exits — those historically lost money).

| Strategy | Idea | Live verdict |
|---|---|---|
| **model** | Online logistic regression predicts `logit(market_price) + learned correction`; trades only when its *raw* edge vs the price is strong. | Best performer, but small sample + selective |
| **graduated** | Auto-trades rules the anti-overfit **gate** has *proven* (e.g. "favorite ≥1.0σ from strike"), ramped from tiny size. | Steady but thin; sensitive to how rich the favorites are |
| **late_fav** | Buys strong late-window favorites (≥Nσ clear of strike) and holds. | Net loser — small wins, occasional full-stake reversals |
| **reversion** | Buys the underpriced ~40–45¢ side after an *overreaction* (a dip), betting it reverts. YES-only (the NO side lost money). | Net loser → repeatedly refined; best case ~break-even |

## The self-learning gate (the important part)

`candidates.py` + `gate.py` + `learn.py` implement an **anti-overfitting
pipeline** so the bot only bets real money on genuine edges:

```
DISCOVERED → SHADOW → GRADUATED → RETIRED
```

A candidate rule (≤3 interpretable predicates) only **graduates** to live
trading after passing **all four** checks:
1. **Out-of-sample only** — judged solely on windows after its creation.
2. **Fee-aware net edge** — must beat the "bet the favorite blindly" baseline
   after fees.
3. **Multiple-testing correction** — Benjamini-Hochberg / bootstrap across all
   candidates, so noise that "looks good by chance" is filtered out.
4. **Stability** — the edge must hold across multiple time blocks.

Graduated rules are traded by the **graduated executor** on a ramp (tiny size
for the first N fills, then full). If a rule's edge decays it's auto-retired.
The **brain** (`brain.py`) mines every settled window for calibration bias and
regime edges, surfaced on the dashboard.

## Safety systems

- **Adaptive sizing** — each strategy risks a % of balance that floats with its
  *recent ROI* (winners scale up, losers shrink). Size-independent signal, so
  no feedback loop.
- **Circuit breaker** — a strategy that loses a set amount *in a row* is benched
  for N windows, then reset.
- **Account hard stop** — total loss from a movable baseline halts live trading
  (`tier 0`) until re-anchored. Tightened as the account shrinks.
- **Position cap** — hard max contracts per market (prevents runaway
  accumulation).
- **One position per window / same-side only** — never opens an opposite-side
  bet that would net/close an existing one (Kalshi nets YES+NO).
- **Cash reconciliation** — every settlement compares the bot's tracked P&L to
  the *real* Kalshi balance; fee-rounding is folded in, deposits/manual trades
  are detected and excluded from bot P&L.
- **V2 order fills confirmed by position delta** — never trusts the async
  `fill_count`; confirms via the actual account position.

## Dashboard

Password-gated web UI at `https://<app>.fly.dev` (HTTP Basic Auth via
`DASH_PASSWORD`). Tabs:
- **Live** — countdown, BTC index vs strike + forecast cone, **open positions**,
  **real Kalshi balance**, **risk & outcome** (P&L, max drawdown, win rate),
  **adaptive bet sizes**, and the engine's minute-by-minute reasoning feed.
- **Trades** — settled ledger + per-strategy scoreboard.
- **Brain / Learning / Horizons** — calibration, the candidate gate leaderboard
  (what's proven vs still shadow), and a multi-horizon (1h/4h/24h) forecaster
  that measures whether longer horizons are predictable (so far: not).

## Layout

```
src/crypto15/       the BTC-15m lab (this project)
  engine.py         the trading loop, strategies, sizing, safety
  candidates.py     candidate rule generator + registry (the gate's input)
  gate.py           the 4-check anti-overfit gate
  learn.py          nightly learning loop + holdout replay
  brain.py          calibration/regime insights from settled windows
  features.py       canonical settled-window store (windows.jsonl)
  model.py          the online logistic model
  data.py           Kalshi index + contract feeds, Coinbase/Yahoo
  ui.py             the dashboard server
  horizons.py       multi-horizon (1h/4h/24h) paper forecaster
src/kalshi/         Kalshi V2 API client + RSA-PSS auth
src/supervisor.py   keeps engine + dashboard alive (Fly entrypoint)
tests/test_engine.py  dependency-free test suite (run before every deploy)
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # add KALSHI_API_KEY_ID + private key path
python -m src.supervisor           # paper
python -m src.supervisor --live    # live (engine gates real-vs-paper internally)
```

Deployed to **Fly.io** (US region — Kalshi is geo-restricted). Secrets
(`KALSHI_API_KEY_ID`, base64 private key, `DASH_PASSWORD`, `LIVE_TRADING`) are
Fly secrets, never in the image. `fly deploy` to ship.

## Testing (required before every deploy)

```bash
./.venv/bin/python tests/test_engine.py     # must be green (pytest not required)
```

Dependency-free, assert-based. Covers fees, the circuit breaker, position
conflicts, cash reconciliation, adaptive sizing, the gate, drawdown, and every
bug that ever cost real money (kept as regression tests).
**Workflow rule:** tests green → `fly deploy` succeeds → `git commit`.

## Security

`.gitignore` excludes `secrets/`, `.env`, `*.pem`, `data/`. The RSA private key
lives only as a base64 Fly secret, decoded at container start — never in git or
the image. The dashboard is password-gated; API responses never leak key
material.

## Sibling project

`../sports-desk/` is the original Kalshi World-Cup / event-arbitrage desk
(maker baskets, implication arb, cross-venue signals). It was split out of this
repo and is **parked** (not deployed).

## Change history

See `IMPROVEMENT_LOG.md` for the running log of every config/algorithm change
and its rationale, and `git log` for the tracked commit history.
