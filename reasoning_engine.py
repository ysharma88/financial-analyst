"""Reasoning engine — synthesizes the 7-pillar narrative verdict.

Rebuilt 2026-09-14 to the interface app.py calls:
    ReasoningEngine().synthesize(company_info, fund_data, fund_result, tech_result,
        recommendation, governance, macro_result, sector_result, news_result,
        risk_profile, sr_levels) -> Verdict

Verdict attributes app.py reads:
    .action .composite_score .confidence .score_color .thesis
    .bull_case (list) .bear_case (list) .catalysts (list) .key_risks (list)
    .action_plan (str) .reasoning_chain (list[ReasoningStep]) .reasoning (str)

ReasoningStep fields app.py reads: .pillar .signal .score .headline .detail
  pillar in {Fundamental, Technical, Governance, Macro, Sector, Sentiment, Risk}
  signal in {BULLISH, BEARISH, NEUTRAL, CAUTION}

Design: each pillar contributes a scored, signed step; steps blend (weighted) into
a composite; the composite maps to an action + confidence. The narrative
(thesis/bull/bear) is assembled deterministically from the pillar steps — if an
LLM provider is configured it may polish the thesis prose, but never the numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ReasoningStep:
    pillar: str
    signal: str          # BULLISH / BEARISH / NEUTRAL / CAUTION
    score: float         # -1..+1
    headline: str
    detail: str = ""


@dataclass
class Verdict:
    action: str = "HOLD"
    composite_score: float = 0.0
    confidence: str = "Medium"
    score_color: str = "#FFD54F"
    thesis: str = ""
    bull_case: list = field(default_factory=list)
    bear_case: list = field(default_factory=list)
    catalysts: list = field(default_factory=list)
    key_risks: list = field(default_factory=list)
    action_plan: str = ""
    reasoning_chain: list = field(default_factory=list)
    reasoning: str = ""


def _signal(score: float) -> str:
    if score > 0.15:
        return "BULLISH"
    if score < -0.15:
        return "BEARISH"
    if score < -0.05:
        return "CAUTION"
    return "NEUTRAL"


# pillar contribution weights toward the composite
_PILLAR_WEIGHTS = {
    "Fundamental": 0.28,
    "Technical": 0.20,
    "Macro": 0.12,
    "Sector": 0.10,
    "Sentiment": 0.12,
    "Governance": 0.09,
    "Risk": 0.09,
}


class ReasoningEngine:
    def synthesize(self, company_info=None, fund_data=None, fund_result=None,
                   tech_result=None, recommendation=None, governance=None,
                   macro_result=None, sector_result=None, news_result=None,
                   risk_profile=None, sr_levels=None) -> Verdict:
        ci = company_info or {}
        ticker = ci.get("ticker", "")
        name = ci.get("name", ticker)
        steps: list = []

        # ---- Fundamental ----------------------------------------------------
        f = getattr(fund_result, "overall_score", 0.0) or 0.0
        f_detail = "; ".join(f"{k}: {v}" for k, v in (getattr(fund_result, "detail", {}) or {}).items())
        f_head = f"Fundamentals {getattr(fund_result, 'rating', '')}".strip()
        # Cyclical "P/E trap" guard: at peak margins a low P/E flatters, so damp a
        # positive score (and a negative one at trough margins). Pass
        # ci["cycle_read"] to supply a precomputed read, or ci["cycle_adjust"]=False
        # to skip. Any failure leaves the raw score untouched.
        if ci.get("cycle_adjust", True) and ticker:
            try:
                import cycle_check
                cread = ci["cycle_read"] if "cycle_read" in ci else cycle_check.assess(ticker)
                f_adj = cycle_check.adjust_score(f, cread)
                if cread is not None and f_adj != f:
                    f_detail = (f"cycle-adjusted {f:+.2f} → {f_adj:+.2f} ({cread.phase}): "
                                f"{cread.note}; " + f_detail)
                    f_head += f" · {cread.phase} (cycle-adjusted)"
                    f = f_adj
            except Exception:
                pass
        steps.append(ReasoningStep("Fundamental", _signal(f), f, f_head, f_detail))

        # ---- Technical ------------------------------------------------------
        t = getattr(tech_result, "overall_score", 0.0) or 0.0
        steps.append(ReasoningStep(
            "Technical", _signal(t), t,
            f"Price action: {getattr(tech_result, 'trend', 'Neutral')}",
            getattr(tech_result, "detail", "")))

        # ---- Macro ----------------------------------------------------------
        macro_score = 0.0
        if macro_result is not None:
            yc = getattr(macro_result, "yield_curve", {}) or {}
            status = yc.get("status")
            macro_score = -0.4 if status == "inverted" else 0.15 if status == "normal" else 0.0
            steps.append(ReasoningStep(
                "Macro", _signal(macro_score), macro_score,
                f"Regime: {getattr(getattr(macro_result,'cycle',None),'phase','')}",
                getattr(macro_result, "summary", "")))

        # ---- Sector ---------------------------------------------------------
        if sector_result is not None and getattr(sector_result, "current_sector", None):
            align = getattr(sector_result, "cycle_alignment", "") or ""
            sec_score = 0.2 if "favored" in align else -0.1 if "laggard" in align else 0.0
            steps.append(ReasoningStep(
                "Sector", _signal(sec_score), sec_score,
                f"Sector: {sector_result.current_sector}", align))

        # ---- Sentiment (news) ----------------------------------------------
        # HIGH-1 guard: only fire the Sentiment pillar when there is ACTUAL scored
        # news. NewsSentimentResult defaults to overall_sentiment=0.0 /
        # sentiment_label="Neutral" (dataclass defaults) when the feed returns
        # nothing — "No recent news available." That fabricated neutral is
        # indistinguishable from a genuine neutral read and, left unguarded, would
        # inject a 0.0-weighted Neutral pillar into every verdict, diluting the
        # composite with a signal built on no evidence. The composite renormalizes
        # by the weights of pillars that actually appended a step (wsum below), so
        # skipping the append cleanly drops Sentiment from the denominator rather
        # than scoring absent news as neutral.
        #
        # ON-SUBJECT guard (tightening): requiring merely ≥1 *article* isn't
        # enough — yfinance routinely returns 10 sector-roundup headlines that
        # only mention the ticker in passing. news_sentiment down-weights those by
        # relevance (<0.5 excluded from the bull/bear/neutral tally) but the
        # recency-only fallback (weights = recency when sum(rel-weighted)<=0) still
        # produces a NON-ZERO overall_sentiment from pure noise — e.g. AMD/GOOGL
        # scoring "+0.5 Bullish" off "0 of 10 on-subject." That fired the pillar on
        # evidence that is, by the analyzer's own relevance judgement, not about the
        # company. Gate on the on-subject count (bullish+bearish+neutral, i.e.
        # articles with relevance>=0.5) instead of the raw article count: if zero
        # headlines are genuinely on-subject, drop Sentiment exactly like empty news.
        on_subject = (getattr(news_result, "bullish_count", 0)
                      + getattr(news_result, "bearish_count", 0)
                      + getattr(news_result, "neutral_count", 0)) if news_result is not None else 0
        if news_result is not None and on_subject >= 1:
            ns = getattr(news_result, "overall_sentiment", 0.0) or 0.0
            total = len(getattr(news_result, "articles", None) or [])
            steps.append(ReasoningStep(
                "Sentiment", _signal(ns), ns,
                f"News sentiment: {getattr(news_result, 'sentiment_label', 'Neutral')}",
                f"{on_subject} of {total} articles on-subject"))

        # ---- Governance (risk subtracts) -----------------------------------
        if governance is not None:
            gr = getattr(governance, "risk_score", 0) or 0
            g_score = -min(0.6, gr / 100 * 1.5)
            if getattr(governance, "red_flags", None):
                steps.append(ReasoningStep(
                    "Governance", "CAUTION" if g_score < -0.1 else "NEUTRAL", g_score,
                    f"Governance risk: {getattr(governance,'overall_risk_level','Low')}",
                    "; ".join(governance.red_flags[:3])))

        # ---- Risk (drawdown/vol) -------------------------------------------
        if risk_profile is not None:
            mdd = getattr(risk_profile, "max_drawdown", None)
            r_score = 0.0
            if mdd is not None:
                r_score = max(-0.5, mdd)   # -50% dd -> -0.5
            steps.append(ReasoningStep(
                "Risk", _signal(r_score), r_score,
                "Risk profile",
                getattr(risk_profile, "detail", "")))

        # ---- composite ------------------------------------------------------
        num = sum(s.score * _PILLAR_WEIGHTS.get(s.pillar, 0.0) for s in steps)
        wsum = sum(_PILLAR_WEIGHTS.get(s.pillar, 0.0) for s in steps)
        composite = round(num / wsum, 3) if wsum else 0.0
        action, color = self._action(composite)
        confidence = self._confidence(steps, composite)

        v = Verdict(
            action=action, composite_score=composite, confidence=confidence,
            score_color=color, reasoning_chain=steps,
        )
        self._narrate(v, name, ticker, steps, ci, fund_result, tech_result)
        return v

    @staticmethod
    def _action(score: float):
        if score > 0.35:
            return "STRONG BUY", "#00C853"
        if score > 0.12:
            return "BUY", "#66BB6A"
        if score > -0.12:
            return "HOLD", "#FFD54F"
        if score > -0.35:
            return "SELL", "#FF8A65"
        return "STRONG SELL", "#FF1744"

    @staticmethod
    def _confidence(steps, composite) -> str:
        bulls = sum(1 for s in steps if s.signal == "BULLISH")
        bears = sum(1 for s in steps if s.signal in ("BEARISH", "CAUTION"))
        agree = max(bulls, bears)
        total = len(steps) or 1
        ratio = agree / total
        if ratio > 0.65 and abs(composite) > 0.2:
            return "High"
        if ratio < 0.5:
            return "Low"
        return "Medium"

    def _narrate(self, v: Verdict, name, ticker, steps, ci, fund_result, tech_result):
        bulls = [s for s in steps if s.signal == "BULLISH"]
        bears = [s for s in steps if s.signal in ("BEARISH", "CAUTION")]
        v.bull_case = [f"{s.pillar}: {s.headline}" + (f" — {s.detail}" if s.detail else "") for s in bulls]
        v.bear_case = [f"{s.pillar}: {s.headline}" + (f" — {s.detail}" if s.detail else "") for s in bears]

        price = ci.get("price")
        beta = ci.get("beta")
        v.key_risks = []
        if beta and beta > 1.8:
            v.key_risks.append(f"High beta ({beta:.2f}) — amplified drawdowns in risk-off tape.")
        for s in bears:
            v.key_risks.append(f"{s.pillar}: {s.detail or s.headline}")

        v.catalysts = []
        f_sig = next((s for s in steps if s.pillar == "Fundamental"), None)
        if f_sig and f_sig.score > 0.2:
            v.catalysts.append("Continued fundamental momentum (margins/growth).")
        t_sig = next((s for s in steps if s.pillar == "Technical"), None)
        if t_sig and t_sig.score > 0.2:
            v.catalysts.append("Technical breakout / trend continuation.")

        v.thesis = (f"{name} ({ticker}): composite {v.composite_score:+.2f} → "
                    f"<b>{v.action}</b> at {v.confidence.lower()} confidence. "
                    f"{len(bulls)} bullish vs {len(bears)} cautionary pillars.")

        v.action_plan = self._plan(v, price, ci)
        v.reasoning = " · ".join(f"{s.pillar} {s.signal} ({s.score:+.2f})" for s in steps)

    @staticmethod
    def _plan(v: Verdict, price, ci) -> str:
        if v.action in ("STRONG BUY", "BUY"):
            return (f"Accumulate on weakness; scale in rather than chase. "
                    f"Size to conviction given {v.confidence.lower()} confidence.")
        if v.action in ("SELL", "STRONG SELL"):
            return "Trim into strength; reduce exposure and redeploy to higher-conviction names."
        return "Hold. Act only if a pre-committed trigger level is hit; don't re-debate intraday."
