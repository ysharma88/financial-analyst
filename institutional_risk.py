"""Institutional-risk analyzer — GEX, smart-money, credit proxy (module-level API).

Rebuilt 2026-09-14 to the app.py interface:
    institutional_risk.analyze(ticker, price, info, income_stmt) -> InstRiskResult

app.py reads NESTED objects off the result 'ir':
    ir.position_summary : str
    ir.gex          -> .above_flip(bool|None) .total_gex .gamma_flip
                       .top_walls[] .top_trapdoors[]  (each: .strike .gex_notional)
    ir.smart_money  -> .concentration_top5 .net_buying_pressure .high_conviction_count
                       .rec_trend .holders[]  (each: .name .pct_held .pct_change)
    ir.credit       -> .cds_proxy_bps .credit_rating_proxy .interest_coverage
                       .debt_to_ebitda .cs01_proxy .dv01_proxy

Honesty note: a real GEX read needs a live dealer-positioning options chain and a
real smart-money read needs parsed 13F filings — neither is available offline here.
Those fields are left None (the UI renders them as "N/A"). We populate only what is
deterministically derivable from `info` + the income statement: a beta-based
volatility-regime label, institutional-ownership level, a leverage-based credit
label, and interest coverage from EBIT / interest expense.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GexRead:
    above_flip: Optional[bool] = None      # price above gamma flip? None = unknown (no chain)
    total_gex: Optional[float] = None
    gamma_flip: Optional[float] = None
    top_walls: list = field(default_factory=list)
    top_trapdoors: list = field(default_factory=list)
    regime_label: str = "—"                # beta-derived volatility read (for narrative)


@dataclass
class SmartMoneyRead:
    concentration_top5: Optional[float] = None
    net_buying_pressure: Optional[float] = None
    high_conviction_count: Optional[int] = None
    rec_trend: str = "N/A"
    holders: list = field(default_factory=list)
    label: str = "—"                       # institutional-ownership read (for narrative)


@dataclass
class CreditRead:
    cds_proxy_bps: Optional[float] = None
    credit_rating_proxy: str = "N/A"
    interest_coverage: Optional[float] = None
    debt_to_ebitda: Optional[float] = None
    cs01_proxy: Optional[float] = None
    dv01_proxy: Optional[float] = None
    label: str = "—"                       # leverage read (for narrative)


@dataclass
class InstRiskResult:
    gex: Optional[GexRead] = None
    smart_money: Optional[SmartMoneyRead] = None
    credit: Optional[CreditRead] = None
    position_summary: str = ""
    overall_signal: str = "Neutral"


def _interest_coverage(income_stmt) -> Optional[float]:
    """EBIT / |Interest Expense| from a yfinance income-statement DataFrame (latest col)."""
    try:
        import pandas as pd
        if income_stmt is None or not hasattr(income_stmt, "index") or income_stmt.empty:
            return None
        col = income_stmt.columns[0]  # most-recent period

        def _row(*names):
            for n in names:
                if n in income_stmt.index:
                    v = income_stmt.loc[n, col]
                    if pd.notna(v):
                        return float(v)
            return None

        ebit = _row("EBIT", "Operating Income", "OperatingIncome")
        interest = _row("Interest Expense", "InterestExpense",
                        "Interest Expense Non Operating", "Net Interest Income")
        if ebit is None or not interest:
            return None
        interest = abs(interest)
        if interest == 0:
            return None
        return round(ebit / interest, 2)
    except Exception:
        return None


def analyze(ticker: str = "", price: float = 0.0, info=None, income_stmt=None) -> InstRiskResult:
    info = info or {}
    r = InstRiskResult(gex=GexRead(), smart_money=SmartMoneyRead(), credit=CreditRead())

    # ── GEX: no live options chain offline → regime label from beta only ──────
    beta = info.get("beta")
    if isinstance(beta, (int, float)):
        r.gex.regime_label = ("High-gamma / volatile (β>1.8)" if beta > 1.8 else
                              "Moderate" if beta > 1.0 else "Low-volatility")
    # above_flip / total_gex / gamma_flip / walls stay None → UI shows "N/A" honestly.

    # ── Smart money: institutional-ownership level (13F parse unavailable) ────
    inst_pct = info.get("heldPercentInstitutions")
    if isinstance(inst_pct, (int, float)):
        r.smart_money.concentration_top5 = None  # need per-holder 13F to compute top-5
        r.smart_money.label = (f"High institutional ownership ({inst_pct*100:.0f}%)" if inst_pct > 0.7
                               else f"Moderate ({inst_pct*100:.0f}%)" if inst_pct > 0.4
                               else f"Low ({inst_pct*100:.0f}%)")

    # ── Credit: leverage label + interest coverage from the income statement ──
    de = info.get("debtToEquity")
    if isinstance(de, (int, float)):
        de_ratio = de / 100 if de > 5 else de
        if de_ratio > 2:
            r.credit.label, r.credit.credit_rating_proxy = "Stretched leverage", "BB / speculative"
        elif de_ratio > 0.8:
            r.credit.label, r.credit.credit_rating_proxy = "Moderate leverage", "BBB / adequate"
        else:
            r.credit.label, r.credit.credit_rating_proxy = "Low leverage", "A / strong"

    r.credit.interest_coverage = _interest_coverage(income_stmt)

    # ── Narrative summary from the human-readable labels ──────────────────────
    r.position_summary = f"{ticker}: {r.smart_money.label}; {r.credit.label}; {r.gex.regime_label}"
    return r


# ── MCP-only entrypoint (not used by the Streamlit UI) ───────────────────────
# The MCP tool get_gamma_exposure calls this directly. A real GEX needs a live
# options chain with dealer-positioning assumptions; yfinance option greeks are
# unreliable (0 OI / impossible IV), so we return an explicit no-chain payload
# rather than fabricating gamma walls.

def compute_gex(ticker: str = "", current_price: float = 0.0) -> dict:
    """Gamma-exposure read. Returns a plain dict for MCP _text().

    Honest degradation: without a reliable options chain we cannot locate the
    gamma flip or size dealer walls, so those fields are None and above_flip is
    unknown. `regime_label` (beta-derived) is the only directional hint here."""
    beta = None
    try:
        import yfinance as yf
        beta = yf.Ticker(ticker).info.get("beta")
    except Exception:
        pass
    regime = "unknown"
    if isinstance(beta, (int, float)):
        regime = ("High-gamma / volatile (β>1.8)" if beta > 1.8 else
                  "Moderate" if beta > 1.0 else "Low-volatility")
    return {
        "ticker": ticker.upper(),
        "current_price": current_price,
        "above_flip": None,
        "total_gex": None,
        "gamma_flip": None,
        "top_walls": [],
        "top_trapdoors": [],
        "regime_label": regime,
        "note": "No reliable options chain offline (yfinance greeks unusable); "
                "gamma flip / walls require a live dealer-positioning feed.",
    }
