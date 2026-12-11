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
"""

from __future__ import annotations

from dataclasses import dataclass, field

# (yfinance camelCase key, StockDataFetcher snake_case key, label)
_SCORED_ISS = (("auditRisk", "audit_risk", "audit"),
               ("compensationRisk", "compensation_risk", "compensation"))
_CONTEXT_ISS = (("boardRisk", "board_risk", "board"),
                ("shareHolderRightsRisk", "shareholder_rights_risk", "shareholder-rights"),
                ("overallRisk", "overall_risk", "overall"))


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

        score = min(100, score)
        level = ("Severe" if score >= 40 else "Elevated" if score >= 20 else
                 "Moderate" if score >= 10 else "Low")
        return GovernanceResult(risk_score=score, overall_risk_level=level,
                                red_flags=flags, positives=positives, context=context)
