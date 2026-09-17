"""Governance & red-flag analysis.

Rebuilt 2026-09-14 to the interface app.py calls:
    GovernanceAnalyzer().analyze(info, company_officers, earnings_history,
                                 governance_scores, insider_purchases) -> GovernanceResult
app.py reads: .overall_risk_level (str) .red_flags (list[str]) .risk_score (0-100)

Deterministic heuristics over yfinance governance fields. Higher risk_score = worse.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GovernanceResult:
    risk_score: int = 0                 # 0 (clean) .. 100 (severe)
    overall_risk_level: str = "Low"
    red_flags: list = field(default_factory=list)
    positives: list = field(default_factory=list)


class GovernanceAnalyzer:
    def analyze(self, info=None, company_officers=None, earnings_history=None,
                governance_scores=None, insider_purchases=None) -> GovernanceResult:
        info = info or {}
        gs = governance_scores or {}
        flags, positives = [], []
        score = 0

        # ISS-style risk scores (1=best, 10=worst) from yfinance
        for key, label in (("auditRisk", "audit"), ("boardRisk", "board"),
                           ("compensationRisk", "compensation"),
                           ("shareHolderRightsRisk", "shareholder-rights"),
                           ("overallRisk", "overall")):
            v = gs.get(key) if isinstance(gs, dict) else getattr(gs, key, None)
            if isinstance(v, (int, float)):
                if v >= 8:
                    flags.append(f"high {label} risk ({int(v)}/10)")
                    score += 12
                elif v <= 3:
                    positives.append(f"low {label} risk ({int(v)}/10)")

        # earnings misses streak
        try:
            misses = 0
            for e in (earnings_history or [])[:4]:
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
                net = insider_purchases.get("net_shares") if isinstance(insider_purchases, dict) else None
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
                                red_flags=flags, positives=positives)
