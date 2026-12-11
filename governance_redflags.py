"""Governance & red-flag analysis.

Rebuilt 2026-09-14 to the interface app.py calls:
    GovernanceAnalyzer().analyze(info, company_officers, earnings_history,
                                 governance_scores, insider_purchases) -> GovernanceResult
app.py reads: .overall_risk_level (str) .red_flags (list[str]) .risk_score (0-100)

Deterministic heuristics over yfinance governance fields. Higher risk_score = worse.

Governance option (b), adopted 2026-10-29: the board, shareholder-rights and
overall ISS deciles are reported in `.context` but not scored or flagged. They
mostly mark founder control and dual-class shares (GOOGL, META, NKE, IBKR,
TSLA), not forensic risk; the overall decile blends them. Audit and
compensation deciles, EPS misses, insider selling and leverage still score.
reports/tier1-before-after-20261024.md §"What this exposes".

Ported from the July analytics module (decided 2026-12-11):
  * VIE structure for US-listed Chinese ADRs: scored +12.
  * Executive pay as a share of net income: +8 above 11%, +12 above 20%.
  * Insider ownership: context only, like the ISS board and shareholder-rights deciles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# (yfinance camelCase key, StockDataFetcher snake_case key, label)
_SCORED_ISS = (("auditRisk", "audit_risk", "audit"),
               ("compensationRisk", "compensation_risk", "compensation"))
_CONTEXT_ISS = (("boardRisk", "board_risk", "board"),
                ("shareHolderRightsRisk", "shareholder_rights_risk", "shareholder-rights"),
                ("overallRisk", "overall_risk", "overall"))

# US-listed Chinese ADRs whose shareholders hold a VIE contract, not the operating
# company (July's list, with two fixes: LULU is Lululemon, a US company, and XPeng is
# a company name; its ticker is XPEV).
_CHINESE_ADR_TICKERS = frozenset({
    "BABA", "JD", "PDD", "BIDU", "NTES", "TME", "VIPS", "IQ", "BILI",
    "TCOM", "EDU", "TAL", "XPEV", "LI", "NIO", "ZH", "DIDI",
})
_CHINESE_ADR_EXCHANGES = frozenset({"HKG", "HKSE", "SHH", "SHZ"})
_CHINESE_ADR_COUNTRIES = frozenset({"china", "hong kong"})

_PAY_THRESHOLD = 0.11      # executive pay as a share of net income
_PAY_SEVERE = 0.20


def _is_chinese_adr(info: dict) -> bool:
    ticker = str(info.get("symbol") or "").upper()
    country = str(info.get("country") or "").lower()
    exchange = str(info.get("exchange") or "").upper()
    return (ticker in _CHINESE_ADR_TICKERS or country in _CHINESE_ADR_COUNTRIES
            or exchange in _CHINESE_ADR_EXCHANGES)


def _pct_fraction(val):
    """yfinance ratios are fractions; anything above 1 is already a percentage."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return round(val * 100, 2) if val <= 1.0 else round(float(val), 2)
    return None


def _last_quarters(earnings_history, n):
    """Most recent n quarters as dicts, from a yfinance DataFrame or a list of dicts."""
    if earnings_history is None:
        return []
    if hasattr(earnings_history, "to_dict") and hasattr(earnings_history, "sort_index"):
        if len(earnings_history) == 0:
            return []
        df = earnings_history.sort_index(ascending=False).head(n)
        return df.to_dict("records")
    return list(earnings_history)[:n]


def _net_insider_shares(insider_purchases):
    """Net shares bought (+) / sold (-) over 6m from yfinance's insider_purchases
    DataFrame (row label "Net Shares Purchased (Sold)", value in "Shares")."""
    df = insider_purchases
    if not hasattr(df, "columns") or len(df) == 0 or "Shares" not in df.columns:
        return None
    label_col = df.columns[0]
    rows = df[df[label_col].astype(str).str.startswith("Net Shares Purchased")]
    if len(rows) == 0:
        return None
    v = rows["Shares"].iloc[0]
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


@dataclass
class GovernanceResult:
    risk_score: int = 0                 # 0 (clean) .. 100 (severe)
    overall_risk_level: str = "Low"
    red_flags: list = field(default_factory=list)
    positives: list = field(default_factory=list)
    context: list = field(default_factory=list)  # unscored ISS deciles (option b)
    insider_ownership_pct: Optional[float] = None
    mgmt_pay_pct: Optional[float] = None         # executive pay as % of net income


class GovernanceAnalyzer:
    def analyze(self, info=None, company_officers=None, earnings_history=None,
                governance_scores=None, insider_purchases=None) -> GovernanceResult:
        info = info or {}
        gs = governance_scores or {}
        flags, positives, context = [], [], []
        score = 0

        # ISS-style risk scores (1=best, 10=worst) from yfinance. Accept both the raw
        # yfinance camelCase keys and the snake_case keys StockDataFetcher.
        # get_governance_scores() returns — reading only camelCase silently dropped them.
        def decile(key, alt):
            if isinstance(gs, dict):
                v = gs.get(key) if gs.get(key) is not None else gs.get(alt)
            else:
                v = getattr(gs, key, None)
            return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None

        for key, alt, label in _SCORED_ISS:
            v = decile(key, alt)
            if v is None:
                continue
            if v >= 8:
                flags.append(f"high {label} risk ({int(v)}/10)")
                score += 12
            elif v <= 3:
                positives.append(f"low {label} risk ({int(v)}/10)")
        for key, alt, label in _CONTEXT_ISS:
            v = decile(key, alt)
            if v is not None:
                context.append(f"{label} risk {int(v)}/10 (ISS; structural, not scored)")

        # earnings misses streak (yfinance gives a DataFrame indexed by quarter;
        # `df or []` raised "truth value is ambiguous" and the except hid it)
        try:
            misses = 0
            for e in _last_quarters(earnings_history, 4):
                act = e.get("epsActual") if isinstance(e, dict) else getattr(e, "epsActual", None)
                est = e.get("epsEstimate") if isinstance(e, dict) else getattr(e, "epsEstimate", None)
                if act is not None and est is not None and act < est:
                    misses += 1
            if misses >= 3:
                flags.append(f"missed EPS {misses} of last 4 quarters")
                score += 10
        except Exception:
            pass

        # insider selling with no buying
        try:
            if insider_purchases is not None:
                net = (insider_purchases.get("net_shares") if isinstance(insider_purchases, dict)
                       else _net_insider_shares(insider_purchases))
                if isinstance(net, (int, float)) and net < 0:
                    flags.append("net insider selling")
                    score += 6
                elif isinstance(net, (int, float)) and net > 0:
                    positives.append("net insider buying")
        except Exception:
            pass

        # negative equity / high leverage
        de = info.get("debtToEquity")
        if isinstance(de, (int, float)) and de > 300:
            flags.append(f"very high leverage (D/E {de:.0f})")
            score += 8

        # executive pay vs net income (scored; on top of the ISS compensation decile)
        mgmt_pay_pct = None
        net_income = info.get("netIncomeToCommon")
        if isinstance(net_income, (int, float)) and net_income > 0:
            total_pay = 0.0
            for off in (company_officers or []):
                if isinstance(off, dict):
                    try:
                        total_pay += float(off.get("totalPay") or 0)
                    except (TypeError, ValueError):
                        pass
            if total_pay > 0:
                pay_ratio = total_pay / net_income
                mgmt_pay_pct = round(pay_ratio * 100, 2)
                if pay_ratio > _PAY_SEVERE:
                    flags.append(f"executive pay {pay_ratio:.0%} of net income (above 20%)")
                    score += 12
                elif pay_ratio > _PAY_THRESHOLD:
                    flags.append(f"executive pay {pay_ratio:.0%} of net income (above 11%)")
                    score += 8

        # VIE structure (scored): US holders own a Cayman shell, not the operating entity.
        # The CCP can unwind the contract, and HFCAA can force a delisting.
        if _is_chinese_adr(info):
            flags.append("VIE structure: US holders own a Cayman shell, not the Chinese operating "
                         "company; the CCP can unwind it, and HFCAA can force a delisting")
            score += 12

        # insider ownership (context only: founder control, not a scored defect)
        insider_pct = _pct_fraction(info.get("heldPercentInsiders"))
        if insider_pct is not None:
            context.append(f"insider ownership {insider_pct:.1f}% (structural; pledge risk not scored)")

        score = min(100, score)
        level = ("Severe" if score >= 40 else "Elevated" if score >= 20 else
                 "Moderate" if score >= 10 else "Low")
        return GovernanceResult(risk_score=score, overall_risk_level=level,
                                red_flags=flags, positives=positives, context=context,
                                insider_ownership_pct=insider_pct, mgmt_pay_pct=mgmt_pay_pct)
