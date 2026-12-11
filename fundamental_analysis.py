"""Fundamental analysis — scores a company's financial quality into [-1, +1].

Rebuilt 2026-09-14 to the interface app.py/mcp_server.py call:
    FundamentalAnalyzer().analyze(fund_data: dict, sector: str) -> FundamentalResult
where fund_data is StockDataFetcher.get_fundamental_data() and the result exposes
`.overall_score` (float, -1..+1) plus component detail for the UI.

Design: deterministic scoring only. Each pillar (valuation, profitability,
growth, financial health, capital returns) maps raw ratios to a [-1,+1] sub-score
via piecewise-linear thresholds, then a weighted blend produces overall_score.
No LLM, no network — pure math on the already-fetched fundamentals dict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


def _clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _lin(x: Optional[float], lo: float, hi: float) -> Optional[float]:
    """Map x from [lo, hi] onto [-1, +1] (linearly, clamped). None-safe.

    lo -> -1, hi -> +1. If lo > hi the scale inverts (lower raw = better),
    which is how we treat 'lower is better' metrics like P/E or debt.
    """
    if x is None:
        return None
    if hi == lo:
        return 0.0
    return _clamp(2 * (x - lo) / (hi - lo) - 1)


@dataclass
class FundamentalResult:
    overall_score: float = 0.0            # -1..+1, the headline app.py reads
    rating: str = "Neutral"               # human label
    components: dict = field(default_factory=dict)   # pillar -> sub-score
    detail: dict = field(default_factory=dict)       # pillar -> explanatory text
    metrics: dict = field(default_factory=dict)      # raw metrics echoed for UI
    flags: list = field(default_factory=list)        # notable positives/negatives

    @property
    def category_scores(self) -> dict:
        """Pillar scores under display names, read by the compare-tab radar in app.py."""
        names = {"valuation": "Valuation", "profitability": "Profitability", "growth": "Growth",
                 "health": "Financial Health", "returns": "Capital Returns"}
        return {names.get(k, k): v for k, v in self.components.items() if v is not None}


def _fcf_yield_score(y: float) -> float:
    """FCF / market cap, banded (July's financial-health bands)."""
    if y > 0.08:
        return 0.7
    if y > 0.04:
        return 0.3
    if y > 0.01:
        return 0.0
    if y > 0:
        return -0.2
    return -0.6


def _spread_score(pp: float) -> float:
    """ROIC minus WACC in percentage points, banded (July's capital-efficiency bands)."""
    if pp > 15:
        return 0.9
    if pp > 5:
        return 0.5
    if pp > 0:
        return 0.1
    if pp > -5:
        return -0.4
    return -0.8


class FundamentalAnalyzer:
    """Weighted five-pillar fundamental score. Sector-aware thresholds are kept
    light — the goal is a robust cross-sectional score, not sector precision."""

    # pillar weights (sum to 1.0)
    WEIGHTS = {
        "valuation": 0.22,
        "profitability": 0.26,
        "growth": 0.22,
        "health": 0.18,
        "returns": 0.12,
    }

    def analyze(self, fund_data: dict, sector: str = "") -> FundamentalResult:
        d = fund_data or {}
        comp: dict = {}
        detail: dict = {}
        flags: list = []

        # ---- Valuation (lower multiples = better; invert scale) --------------
        val_parts = []
        pe = d.get("pe_forward") or d.get("pe_trailing")
        if pe and pe > 0:
            val_parts.append(_lin(pe, 45, 8))          # 8x -> +1, 45x -> -1
        peg = d.get("peg_ratio")
        if peg and peg > 0:
            val_parts.append(_lin(peg, 3.0, 0.8))
        ps = d.get("ps_ratio")
        if ps and ps > 0:
            val_parts.append(_lin(ps, 15, 1))
        ev_eb = d.get("ev_ebitda")
        if ev_eb and ev_eb > 0:
            val_parts.append(_lin(ev_eb, 30, 6))
        comp["valuation"] = _avg(val_parts)
        detail["valuation"] = (f"fwd P/E {pe:.1f}" if pe else "P/E n/a") + \
            (f", PEG {peg:.2f}" if peg else "")

        # ---- Profitability ---------------------------------------------------
        prof_parts = []
        for key, lo, hi in (("net_margin", 0.0, 0.30),
                            ("operating_margin", 0.0, 0.35),
                            ("gross_margin", 0.10, 0.70)):
            v = d.get(key)
            if v is not None:
                prof_parts.append(_lin(v, lo, hi))
        roe = d.get("roe")
        if roe is not None:
            prof_parts.append(_lin(roe, 0.0, 0.35))
        comp["profitability"] = _avg(prof_parts)
        nm = d.get("net_margin")
        detail["profitability"] = (f"net margin {nm*100:.1f}%" if nm is not None else "margins n/a") + \
            (f", ROE {roe*100:.1f}%" if roe is not None else "")
        if roe is not None and roe > 0.25:
            flags.append(f"strong ROE {roe*100:.0f}%")

        # ---- Growth ----------------------------------------------------------
        grow_parts = []
        rg = d.get("revenue_growth")
        if rg is not None:
            grow_parts.append(_lin(rg, -0.05, 0.30))
        eg = d.get("earnings_growth")
        if eg is not None:
            grow_parts.append(_lin(eg, -0.10, 0.40))
        eqg = d.get("earnings_quarterly_growth")
        if eqg is not None:
            grow_parts.append(_lin(eqg, -0.10, 0.40))
        comp["growth"] = _avg(grow_parts)
        detail["growth"] = (f"rev growth {rg*100:.1f}%" if rg is not None else "growth n/a") + \
            (f", EPS growth {eg*100:.1f}%" if eg is not None else "")
        if rg is not None and rg < 0:
            flags.append(f"revenue contracting {rg*100:.0f}%")

        # ---- Financial health (lower leverage = better) ----------------------
        health_parts = []
        de = d.get("debt_to_equity")
        if de is not None:
            # fund_data["debt_to_equity"] is yfinance's percent form (150 = 1.5x) —
            # always. The old "/100 only if > 5" guess read a near-debt-free 3.5 (0.035x)
            # as 3.5x and scored it -1.
            de_ratio = de / 100
            health_parts.append(_lin(de_ratio, 2.5, 0.0))
        cr = d.get("current_ratio")
        if cr is not None:
            health_parts.append(_lin(cr, 0.8, 2.5))
        qr = d.get("quick_ratio")
        if qr is not None:
            health_parts.append(_lin(qr, 0.5, 1.8))
        # FCF yield (FCF / market cap) when market cap is known; otherwise the sign.
        fcf = d.get("free_cashflow")
        mc = d.get("market_cap")
        fcf_yield = (fcf / mc) if (fcf is not None and mc and mc > 0) else None
        if fcf_yield is not None:
            health_parts.append(_fcf_yield_score(fcf_yield))
        elif fcf is not None:
            health_parts.append(0.5 if fcf > 0 else -0.7)
        comp["health"] = _avg(health_parts)
        detail["health"] = (f"D/E {de:.0f}" if de is not None else "leverage n/a") + \
            (f", current ratio {cr:.2f}" if cr is not None else "") + \
            (f", FCF yield {fcf_yield*100:.1f}%" if fcf_yield is not None else "")
        if fcf is not None and fcf < 0:
            flags.append("negative free cash flow")

        # ---- Capital returns / efficiency ------------------------------------
        ret_parts = []
        roic = d.get("roic")
        if roic is not None:
            ret_parts.append(_lin(roic, 0.0, 0.25))
        roa = d.get("roa")
        if roa is not None:
            ret_parts.append(_lin(roa, 0.0, 0.15))
        dy = d.get("dividend_yield")
        if dy:
            ret_parts.append(_clamp(_lin(dy, 0.0, 0.05) * 0.5 + 0.1))
        # ROIC - WACC spread: the value-creation test that ROIC alone cannot make.
        wacc = d.get("wacc")
        spread_pp = None
        if roic is not None and wacc is not None:
            spread_pp = (roic - wacc) * 100
            ret_parts.append(_spread_score(spread_pp))
        comp["returns"] = _avg(ret_parts)
        detail["returns"] = (f"ROIC {roic*100:.1f}%" if roic is not None else "ROIC n/a") + \
            (f", ROIC-WACC {spread_pp:+.1f}pp" if spread_pp is not None else "")

        # ---- Weighted blend --------------------------------------------------
        num = 0.0
        wsum = 0.0
        for pillar, w in self.WEIGHTS.items():
            s = comp.get(pillar)
            if s is not None:
                num += s * w
                wsum += w
        overall = _clamp(num / wsum) if wsum else 0.0

        return FundamentalResult(
            overall_score=round(overall, 3),
            rating=_rating(overall),
            components={k: (round(v, 3) if v is not None else None) for k, v in comp.items()},
            detail=detail,
            metrics={
                "pe_forward": d.get("pe_forward"), "pe_trailing": d.get("pe_trailing"),
                "roe": roe, "net_margin": nm, "revenue_growth": rg,
                "debt_to_equity": de, "roic": roic, "free_cashflow": fcf,
            },
            flags=flags,
        )


def _avg(parts: list) -> Optional[float]:
    vals = [p for p in parts if p is not None]
    return sum(vals) / len(vals) if vals else None


def _rating(score: float) -> str:
    if score > 0.35:
        return "Strong"
    if score > 0.12:
        return "Above Average"
    if score > -0.12:
        return "Neutral"
    if score > -0.35:
        return "Below Average"
    return "Weak"
