"""Two-stage DCF intrinsic valuation.

Rebuilt 2026-09-14 to the interface app.py/mcp_server.py call:
    DCFValuator().compute(info: dict, income_stmt, balance_sheet, cashflow) -> DCFResult
Attributes app.py reads:
    .intrinsic_value .current_price .upside_pct .margin_of_safety .valuation_label
    .fcf_base .wacc .growth_stage1 .growth_stage2 .terminal_growth
    .sensitivity  (dict {(wacc, growth): intrinsic})   .error (str|None)

Model: FCF-to-firm base -> 5yr stage-1 growth -> 5yr fade to terminal -> Gordon
terminal value, discounted at WACC, per-share on diluted shares, net of net debt.
All deterministic. Any missing input yields a DCFResult with `.error` set rather
than raising, so app.py's `if dcf.error` branch renders cleanly.

NOTE (carried from prior guidance): ADR unit mismatches (e.g. a KRW-vs-USD share
count) can produce absurd intrinsic values. We guard with a sanity clamp and set
`.error` when the implied upside is beyond +/-1000%, so a corrupt DCF is flagged
rather than trusted (this is the SKHY $58,790 failure mode).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd


# Discount-rate inputs. Shared with data_fetcher._compute_wacc so the DCF and the
# fundamentals panel agree on WACC.
RF_DEFAULT = 0.045     # risk-free fallback when ^TNX is unavailable
ERP = 0.055            # equity risk premium
BETA_DEFAULT = 1.1     # used only when beta is missing (callers disclose this)
BETA_CAP = 1.75        # extreme trailing betas are blended 50/50 toward the cap


def _stmt_first(df, label: str) -> Optional[float]:
    """First (most recent) non-NaN value of a statement row, or None."""
    try:
        if df is None or label not in df.index:
            return None
        v = float(df.loc[label].iloc[0])
        return None if math.isnan(v) else v
    except Exception:
        return None


def blended_wacc(info: dict, income_stmt=None, risk_free: float = RF_DEFAULT):
    """WACC = E/V * Re + D/V * Rd * (1 - t).

    Re = rf + beta * ERP, with betas above BETA_CAP blended 50/50 toward the cap.
    Rd = interest expense / total debt, else rf + 1.5%. t is the statement's
    effective tax rate, else 21%.

    Returns (wacc, beta_defaulted), or None when market cap is unavailable.
    """
    info = info or {}
    raw_beta = info.get("beta")
    beta_defaulted = not raw_beta
    beta = float(raw_beta) if raw_beta else BETA_DEFAULT
    if beta > BETA_CAP:
        beta = (beta + BETA_CAP) / 2

    market_cap = info.get("marketCap") or 0
    total_debt = info.get("totalDebt") or 0
    if market_cap <= 0:
        return None
    total_value = market_cap + total_debt

    cost_equity = risk_free + beta * ERP

    interest = _stmt_first(income_stmt, "Interest Expense")
    if interest and total_debt > 0:
        cost_debt = abs(interest) / total_debt
    else:
        cost_debt = risk_free + 0.015

    tax_rate = _stmt_first(income_stmt, "Tax Rate For Calcs") or 0.21

    e_weight = market_cap / total_value
    d_weight = total_debt / total_value
    wacc = e_weight * cost_equity + d_weight * cost_debt * (1 - tax_rate)
    return wacc, beta_defaulted


@dataclass
class DCFResult:
    intrinsic_value: Optional[float] = None
    current_price: Optional[float] = None
    upside_pct: Optional[float] = None          # fraction, e.g. 0.15 = +15%
    margin_of_safety: Optional[float] = None     # fraction
    valuation_label: str = "N/A"
    fcf_base: Optional[float] = None
    wacc: Optional[float] = None
    growth_stage1: Optional[float] = None
    growth_stage2: Optional[float] = None
    terminal_growth: Optional[float] = None
    sensitivity: dict = field(default_factory=dict)
    error: Optional[str] = None
    assumptions_note: str = ""   # discloses any defaulted input (e.g. beta) that drives the discount rate


def _row(df, *names) -> Optional[float]:
    """First matching row's most-recent value from a yfinance statement frame."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    for nm in names:
        for idx in df.index:
            if nm.lower() in str(idx).lower():
                try:
                    v = df.loc[idx].dropna()
                    if len(v):
                        return float(v.iloc[0])
                except Exception:
                    continue
    return None


class DCFValuator:
    DEFAULT_TERMINAL = 0.025
    HORIZON_1 = 5      # stage-1 years
    HORIZON_2 = 5      # fade years

    def compute(self, info: dict, income_stmt=None, balance_sheet=None,
                cashflow=None) -> DCFResult:
        info = info or {}
        price = info.get("currentPrice") or info.get("regularMarketPrice")

        # ---- FCF base -------------------------------------------------------
        fcf = info.get("freeCashflow")
        if not fcf:
            ocf = _row(cashflow, "Operating Cash Flow", "Total Cash From Operating")
            capex = _row(cashflow, "Capital Expenditure")
            if ocf is not None:
                fcf = ocf + (capex or 0)   # capex is negative in the statement
        if not fcf or fcf <= 0:
            return DCFResult(current_price=price, error="no positive free cash flow to discount")

        shares = info.get("sharesOutstanding") or info.get("impliedSharesOutstanding")
        if not shares or shares <= 0:
            return DCFResult(current_price=price, fcf_base=fcf, error="shares outstanding unavailable")

        # ---- growth + discount assumptions ----------------------------------
        g1 = _bounded(info.get("earningsGrowth") or info.get("revenueGrowth") or 0.08, 0.02, 0.30)
        term = self.DEFAULT_TERMINAL
        g2 = (g1 + term) / 2
        wacc, _beta_defaulted = self._wacc(info, income_stmt)

        net_debt = (info.get("totalDebt") or 0) - (info.get("totalCash") or 0)

        intrinsic = self._intrinsic(fcf, g1, g2, term, wacc, shares, net_debt)

        # ---- sanity guard (ADR/unit corruption) -----------------------------
        result = DCFResult(
            intrinsic_value=round(intrinsic, 2),
            current_price=price,
            fcf_base=fcf, wacc=round(wacc, 4),
            growth_stage1=round(g1, 4), growth_stage2=round(g2, 4),
            terminal_growth=term,
            assumptions_note=("beta unavailable — WACC uses a default beta of 1.1"
                              if _beta_defaulted else ""),
        )
        if price and price > 0:
            up = intrinsic / price - 1
            if abs(up) > 10:   # >|1000%| — almost certainly a unit mismatch
                result.error = (f"implausible intrinsic ${intrinsic:,.0f} vs price ${price:.2f} "
                                f"(likely ADR/unit mismatch — ignore DCF)")
                result.valuation_label = "N/A (unit error)"
                return result
            result.upside_pct = round(up, 4)
            # Margin of safety = cushion as a share of intrinsic value (1 - price/value).
            # Upside is value/price - 1; the two are different measures, not aliases.
            # Undefined when intrinsic value is non-positive.
            if intrinsic > 0:
                result.margin_of_safety = round(1 - price / intrinsic, 4)
            result.valuation_label = ("Undervalued" if up > 0.15 else
                                      "Overvalued" if up < -0.15 else "Fairly Valued")

        # ---- sensitivity grid (wacc x terminal growth) ----------------------
        grid = {}
        for dw in (-0.01, 0.0, 0.01):
            for dg in (-0.005, 0.0, 0.005):
                w = round(wacc + dw, 4)
                t = round(term + dg, 4)
                if w <= t:
                    continue
                iv = self._intrinsic(fcf, g1, g2, t, w, shares, net_debt)
                grid[(w, t)] = round(iv, 2)
        result.sensitivity = grid
        return result

    def _intrinsic(self, fcf, g1, g2, term, wacc, shares, net_debt) -> float:
        if wacc <= term:
            wacc = term + 0.02   # keep Gordon denominator positive
        pv = 0.0
        cf = fcf
        # stage 1: constant high growth
        for yr in range(1, self.HORIZON_1 + 1):
            cf *= (1 + g1)
            pv += cf / (1 + wacc) ** yr
        # stage 2: linear fade g1 -> term
        last = cf
        for j, yr in enumerate(range(self.HORIZON_1 + 1, self.HORIZON_1 + self.HORIZON_2 + 1), 1):
            g = g1 + (term - g1) * (j / self.HORIZON_2)
            last *= (1 + g)
            pv += last / (1 + wacc) ** yr
        # terminal value (Gordon) on final-year FCF
        tv = last * (1 + term) / (wacc - term)
        pv += tv / (1 + wacc) ** (self.HORIZON_1 + self.HORIZON_2)
        equity = pv - net_debt
        return equity / shares

    @staticmethod
    def _wacc(info: dict, income_stmt=None) -> tuple[float, bool]:
        """Blended WACC (shared formula, see blended_wacc), clamped to a sane band.
        Falls back to a CAPM cost of equity when market cap is unavailable.
        Returns (wacc, beta_defaulted) so the caller can disclose when beta was
        substituted rather than sourced — it silently changes the discount rate."""
        res = blended_wacc(info, income_stmt)
        if res is None:
            raw_beta = (info or {}).get("beta")
            beta = float(raw_beta) if raw_beta else BETA_DEFAULT
            return _bounded(RF_DEFAULT + beta * ERP, 0.07, 0.16), not raw_beta
        wacc, beta_defaulted = res
        return _bounded(wacc, 0.07, 0.16), beta_defaulted


def _bounded(x: float, lo: float, hi: float) -> float:
    try:
        return max(lo, min(hi, float(x)))
    except Exception:
        return lo
