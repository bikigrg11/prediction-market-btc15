"""All gate thresholds in one place (spec §8).

These numbers ARE the risk policy. They are deliberately conservative — the
whole point of the rebuild is that the gate defends against overfit ghosts, so
the defaults err toward graduating *nothing* rather than graduating noise. Loosen
them only with eyes open; a loose gate is just an automatic money incinerator
with extra steps.

Nothing here touches real money on its own: execution is wired OFF until you
flip LIVE_EXECUTION true *and* a candidate has actually graduated.
"""
from __future__ import annotations

# --- eligibility -----------------------------------------------------------
MIN_OOS_WINDOWS = 200          # out-of-sample settlements a candidate must
                               # accumulate AFTER its creation before it can be
                               # judged at all. ~2 days of 15-min windows.

# --- edge bar --------------------------------------------------------------
# Net $ per contract per fired window, AFTER the 0.07*c*p*(1-p) fee, AND it must
# beat "bet the favorite on every window" by at least this much. Expressed per
# $1 contract (i.e. in cents of edge). 0.01 = 1c net edge per contract.
MIN_NET_EDGE_PER_WINDOW = 0.01

# --- multiple-testing correction ------------------------------------------
# Benjamini-Hochberg false-discovery-rate control across all candidates scored
# in an epoch. With many candidates, this is THE check that stops the 507-window
# "looked good by chance" failure. Lower q = stricter.
FDR_Q = 0.05
# Fallback if you prefer the simpler, stricter Bonferroni (alpha / N_candidates):
BONFERRONI_ALPHA = 0.05
USE_FDR = True                 # True: Benjamini-Hochberg; False: Bonferroni
# Significance test: bootstrap is more robust than the normal approximation for
# the skewed, heavy-tailed P&L of binary contracts (a few full wins/losses
# dominate). Falls back to the normal approx if disabled.
USE_BOOTSTRAP = True
BOOTSTRAP_N = 2000

# --- stability -------------------------------------------------------------
# The OOS fired windows are split into this many equal time blocks; the edge
# must be positive in at least MIN_STABLE_BLOCKS of them. Defends against one
# lucky streak (exactly what +$23 on 39/40 with one −$18 reversal would fail).
N_STABLE_BLOCKS = 3
MIN_STABLE_BLOCKS = 2          # positive in >= 2 of 3 blocks

# --- decay / continuous re-proof ------------------------------------------
# A GRADUATED candidate is demoted to RETIRED if its rolling OOS net edge sits
# below MIN_NET_EDGE_PER_WINDOW for this many consecutive newly-settled fired
# windows. Edges in efficient markets decay; assume yours is temporary.
DECAY_WINDOWS = 40

# --- execution ramp (only relevant once something graduates) --------------
LIVE_EXECUTION = True          # LIVE 2026-06-22 (user): held-to-settlement only —
                               # late_fav + reversion. Stops/model/flips/horizon
                               # trades all OFF (each was a confirmed loser).
# LIVE_EXECUTION = True        # (user 2026-06-19). The −61/+299 swings were
                               # the USER's manual trades, not the bot. V2 order
                               # endpoint validated; backstops: 12-contract cap
                               # per market + one-order-per-window. ~$5/trade.
                               # Enables the engine's refined late-favorite
                               # strategy live (≥1σ clear, ~$5/trade). The gated
                               # candidate system keeps learning in shadow and
                               # takes over execution as real rules graduate.
LIVE_SIZE_FRACTION = 0.1       # start real orders at 10% size...
RAMP_WINDOWS = 50              # ...for this many real fired windows, then full
                               # only if live results track shadow results.
MAX_REAL_EXPOSURE = 20.0       # hard cap on total real $ at risk, ALWAYS on.

# --- inherited safety rails (unchanged from the engine) -------------------
DAILY_LOSS_LIMIT = -12.0
HARD_STOP = -18.0
