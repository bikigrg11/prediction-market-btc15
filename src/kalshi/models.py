"""Typed views over Kalshi API objects. Prices are floats in dollars."""
from __future__ import annotations

from dataclasses import dataclass, field


def _f(v, default=None):
    if v in (None, ""):
        return default
    return float(v)


@dataclass
class Market:
    ticker: str
    event_ticker: str
    title: str
    subtitle: str            # outcome label, e.g. "Mexico", "Tie", "Spain"
    status: str
    yes_bid: float | None
    yes_ask: float | None
    no_bid: float | None
    no_ask: float | None
    yes_bid_size: float
    yes_ask_size: float
    volume_24h: float
    close_time: str
    expected_expiration: str
    raw: dict = field(repr=False, default_factory=dict)

    @classmethod
    def from_api(cls, m: dict) -> "Market":
        return cls(
            ticker=m["ticker"],
            event_ticker=m.get("event_ticker", ""),
            title=m.get("title", ""),
            subtitle=m.get("yes_sub_title") or m.get("subtitle") or "",
            status=m.get("status", ""),
            yes_bid=_f(m.get("yes_bid_dollars")),
            yes_ask=_f(m.get("yes_ask_dollars")),
            no_bid=_f(m.get("no_bid_dollars")),
            no_ask=_f(m.get("no_ask_dollars")),
            yes_bid_size=_f(m.get("yes_bid_size_fp"), 0.0) or 0.0,
            yes_ask_size=_f(m.get("yes_ask_size_fp"), 0.0) or 0.0,
            volume_24h=_f(m.get("volume_24h_fp"), 0.0) or 0.0,
            close_time=m.get("close_time", ""),
            # game markets keep a far-future close_time backstop; the real
            # match end is expected_expiration_time
            expected_expiration=m.get("expected_expiration_time", ""),
            raw=m,
        )

    @property
    def has_two_sided_book(self) -> bool:
        return None not in (self.yes_bid, self.yes_ask, self.no_bid, self.no_ask)

    @property
    def spread(self) -> float | None:
        if self.yes_bid is None or self.yes_ask is None:
            return None
        return round(self.yes_ask - self.yes_bid, 4)


@dataclass
class Event:
    event_ticker: str
    title: str
    mutually_exclusive: bool
    markets: list[Market]

    @classmethod
    def from_api(cls, e: dict) -> "Event":
        return cls(
            event_ticker=e.get("event_ticker", ""),
            title=e.get("title", ""),
            mutually_exclusive=bool(e.get("mutually_exclusive")),
            markets=[Market.from_api(m) for m in e.get("markets") or []],
        )
