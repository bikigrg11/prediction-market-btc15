"""Online logistic regression for 15-minute BTC windows.

Pure-python SGD over a named feature vector. The market's own price is a
feature, so the model learns the *residual* — when do momentum, cross-asset
moves and distance-to-strike say the market is wrong, and by how much.

Honesty is built in: every prediction is scored against the market baseline
(using the market price as the probability). The model is only marked READY
when its rolling log-loss beats the market's over the last 100 settled
windows — until then the paper trader stakes the minimum and we treat it as
a student, not a signal.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from ..config import DATA_DIR

MODEL_FILE = DATA_DIR / "crypto15_model.json"

FEATURES = ["bias", "market_p", "dist_sd", "ret1", "ret5", "ret15",
            "vol15", "eth_ret5", "spy_ret5", "qqq_ret5",
            "corr_spy", "corr_eth", "time_left",
            # round 1-12 additions: microstructure + dynamics
            "ob_imbal",      # order-book imbalance (bid_sz-ask_sz)/(sum)
            "ret30s",        # very-short momentum (3 ticks)
            "accel",         # momentum acceleration (ret1 - ret5/5)
            "volvol",        # vol-of-vol (instability)
            "regime",        # trend strength of recent path [-1,1]
            "dist_x_mom",    # distance × short momentum interaction
            "spread",        # book spread (illiquidity proxy)
            "dist_sq",       # squared distance (nonlinearity)
            "time_x_dist",   # time-left × distance (urgency interaction)
            # round 2 (2026-06-15): BIGGER-PICTURE context beyond this window —
            # the hourly view that signals late-reversal likelihood
            "ret_1h",        # 1-hour return (broader momentum)
            "ret_4h",        # 4-hour return (trend)
            "pos_in_1h",     # position in the last hour's range (0-1)
            "pos_in_4h",     # position in the last 4h range (0-1)
            "hourly_trend",  # trendiness over recent hours [-1,1]
            "ctx_x_dist"]    # hourly-position × distance (reversal interaction)

# Residual-on-market architecture: the model predicts the market's implied
# probability PLUS a learned correction. So it starts exactly as good as the
# market and only deviates where a feature robustly helps — it can't overfit
# its way to being much WORSE than the market (the bug we found at 22 windows).
# market_p is the anchor (not a learned weight); everything else is the residual.
RESIDUAL_FEATURES = [f for f in FEATURES if f not in ("market_p", "bias")]

LR = 0.04
L2 = 5e-3            # strong regularization: kill spurious weights on small data
EPOCHS = 5
BUFFER_MAX = 3000
READY_WINDOW = 100


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30, min(30, z))))


def _logit(p: float) -> float:
    p = min(1 - 1e-5, max(1e-5, p))
    return math.log(p / (1 - p))


class WindowModel:
    def __init__(self):
        if MODEL_FILE.exists():
            with open(MODEL_FILE) as f:
                d = json.load(f)
        else:
            d = {}
        # market_p starts as the whole model: weight it strongly via training
        self.w = {k: d.get("w", {}).get(k, 0.0) for k in FEATURES}
        self.buffer = d.get("buffer", [])
        self.scores = d.get("scores", [])     # [model_ll, market_ll, brier]
        # reliability bins: predicted-prob decile -> [sum_pred, sum_outcome, n]
        self.reliability = d.get("reliability",
                                 {str(i): [0.0, 0.0, 0] for i in range(10)})

    def save(self):
        DATA_DIR.mkdir(exist_ok=True)
        tmp = MODEL_FILE.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump({"w": self.w, "buffer": self.buffer[-BUFFER_MAX:],
                       "scores": self.scores[-1000:],
                       "reliability": self.reliability}, f)
        tmp.replace(MODEL_FILE)

    def predict(self, x: dict) -> float:
        # anchor on the market's implied probability, add a learned residual
        base = _logit(x.get("market_p", 0.5))
        resid = self.w.get("bias", 0.0) + sum(
            self.w[k] * x.get(k, 0.0) for k in RESIDUAL_FEATURES)
        return _sigmoid(base + resid)

    def feature_importance(self) -> dict:
        """|weight| × feature-spread over the buffer = real influence on the
        decision, not just raw coefficient size."""
        if len(self.buffer) < 20:
            return {k: abs(self.w[k]) for k in FEATURES if k != "bias"}
        imp = {}
        for k in FEATURES:
            if k == "bias":
                continue
            vals = [xi.get(k, 0.0) for xi, _ in self.buffer[-500:]]
            mean = sum(vals) / len(vals)
            sd = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
            imp[k] = abs(self.w[k]) * (sd or 1.0)
        return imp

    def learn(self, x: dict, outcome_yes: bool):
        """Add a settled window and retrain over the replay buffer."""
        y = 1.0 if outcome_yes else 0.0
        eps = 1e-6
        p_model = min(1 - eps, max(eps, self.predict(x)))
        p_mkt = min(1 - eps, max(eps, x.get("market_p", 0.5)))
        self.scores.append([
            -(y * math.log(p_model) + (1 - y) * math.log(1 - p_model)),
            -(y * math.log(p_mkt) + (1 - y) * math.log(1 - p_mkt)),
            (p_model - y) ** 2])                       # Brier
        b = self.reliability.setdefault(str(min(9, int(p_model * 10))),
                                        [0.0, 0.0, 0])
        b[0] += p_model; b[1] += y; b[2] += 1
        self.buffer.append([x, y])
        data = self.buffer[-BUFFER_MAX:]
        # decaying learning rate: stabilize as evidence grows
        lr = LR / (1 + len(self.scores) / 500)
        for _ in range(EPOCHS):
            random.shuffle(data)
            for xi, yi in data:
                p = self.predict(xi)
                g = p - yi
                # gradient only on the residual weights (market_p is the fixed
                # anchor, not learned); strong L2 shrinks spurious weights
                self.w["bias"] -= lr * (g + L2 * self.w.get("bias", 0.0))
                for k in RESIDUAL_FEATURES:
                    self.w[k] -= lr * (g * xi.get(k, 0.0) + L2 * self.w[k])
        self.save()

    def readiness(self) -> dict:
        n = len(self.scores)
        recent = self.scores[-READY_WINDOW:]
        if not recent:
            return {"settled": n, "ready": False, "model_ll": None,
                    "market_ll": None}
        mll = sum(s[0] for s in recent) / len(recent)
        kll = sum(s[1] for s in recent) / len(recent)
        brier = sum((s[2] if len(s) > 2 else 0) for s in recent) / len(recent)
        return {"settled": n,
                "ready": n >= READY_WINDOW and mll < kll,
                "model_ll": round(mll, 4), "market_ll": round(kll, 4),
                "brier": round(brier, 4),
                "edge_vs_market": round(kll - mll, 4)}

    def reliability_curve(self) -> list:
        """Per-decile (avg predicted, actual frequency, n) — is 0.7 really
        70%? The closer to the diagonal, the better-calibrated."""
        out = []
        for i in range(10):
            s = self.reliability.get(str(i), [0.0, 0.0, 0])
            if s[2] >= 3:
                out.append({"pred": round(s[0] / s[2], 3),
                            "actual": round(s[1] / s[2], 3), "n": s[2]})
        return out
