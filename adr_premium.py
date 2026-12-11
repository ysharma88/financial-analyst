"""ADR premium tracker — how far a US-listed receipt trades above its home shares.

    premium(ticker, period="6mo") -> PremiumRead | None

premium = ADR price / (home price ÷ FX × ordinary shares per ADR) − 1

Caveat shown in the UI: home and US sessions don't overlap (Seoul closes 06:30
UTC, Nasdaq 20:00 UTC), so a single day's reading carries timing noise. Read the
trend and the 20-day average, not one print.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

# ords_per_adr: SKHY = 10 ADSs per SK hynix common share (0.1). Consistent with
# yfinance's share count (10x the Seoul count) and with press-reported premia
# (~38-42%, Sep–Oct 2026). Change here if the depositary ratio changes.
ADR_MAP = {
    "SKHY": {"local": "000660.KS", "fx": "KRW=X", "ords_per_adr": 0.1,
             "local_name": "SK hynix (Seoul)", "ccy": "KRW",
             "session_note": "Seoul opens 11:00 Sydney (AEDT) — an early read before the US session."},
}


@dataclass
class PremiumRead:
    ticker: str
    local: str
    adr_price: float
    local_price: float
    fx: float
    fair_adr: float               # home price converted to one ADR, in USD
    premium: float                # latest
    premium_20d: Optional[float]
    premium_min: float
    premium_max: float
    history: pd.DataFrame         # columns: adr, local, fx, fair_adr, premium
    cfg: dict

    def adr_at(self, prem: float) -> float:
        """ADR price if the premium moved to `prem` at today's home price."""
        return self.fair_adr * (1 + prem)

    def local_trigger(self, adr_level: float, prem: Optional[float] = None) -> float:
        """Home-market price at which the ADR hits `adr_level`, for a given premium."""
        p = self.premium if prem is None else prem
        return adr_level / (1 + p) / self.cfg["ords_per_adr"] * self.fx


def supported(ticker: str) -> bool:
    return (ticker or "").upper() in ADR_MAP


def premium(ticker: str, period: str = "6mo") -> Optional[PremiumRead]:
    cfg = ADR_MAP.get((ticker or "").upper())
    if not cfg:
        return None
    try:
        import yfinance as yf
        ser = {}
        for k, sym in (("adr", ticker.upper()), ("local", cfg["local"]), ("fx", cfg["fx"])):
            h = yf.Ticker(sym).history(period=period)["Close"].dropna()
            h.index = h.index.tz_localize(None).normalize()
            ser[k] = h
        # Premium history only on days the ADR actually printed (home/FX
        # forward-filled onto those dates) — no stale-ADR rows.
        df = pd.concat(ser, axis=1, sort=True).ffill()
        df = df.loc[df.index.isin(ser["adr"].index)].dropna()
        if df.empty:
            return None
        df["fair_adr"] = df["local"] / df["fx"] * cfg["ords_per_adr"]
        df["premium"] = df["adr"] / df["fair_adr"] - 1
        last = df.iloc[-1]
        # "Now" uses the freshest home price / FX (Seoul may have traded since
        # the last US close), with the last observed premium.
        local_now, fx_now = float(ser["local"].iloc[-1]), float(ser["fx"].iloc[-1])
        return PremiumRead(
            ticker=ticker.upper(), local=cfg["local"],
            adr_price=float(last["adr"]), local_price=local_now,
            fx=fx_now, fair_adr=local_now / fx_now * cfg["ords_per_adr"],
            premium=float(last["premium"]),
            premium_20d=float(df["premium"].tail(20).mean()) if len(df) >= 5 else None,
            premium_min=float(df["premium"].min()), premium_max=float(df["premium"].max()),
            history=df, cfg=cfg)
    except Exception:
        return None
