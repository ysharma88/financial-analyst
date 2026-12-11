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


def _gex_read(inst_risk) -> tuple:
    """Dealer gamma regime: (score nudge, note). No chain -> no nudge."""
    gex = getattr(inst_risk, "gex", None)
    above = getattr(gex, "above_flip", None)
    if above is None:
        return 0.0, ""
    flip = f"${gex.gamma_flip:.0f}" if getattr(gex, "gamma_flip", None) else "N/A"
    if above:
        return 0.05, f"Dealers in positive GEX regime (stable, flip at {flip})."
    return -0.08, f"Dealers in negative GEX regime (volatile, flip at {flip}) — moves amplified."


class ReasoningEngine:
    def synthesize(self, company_info=None, fund_data=None, fund_result=None,
                   tech_result=None, recommendation=None, governance=None,
                   macro_result=None, sector_result=None, news_result=None,
                   risk_profile=None, sr_levels=None, options_result=None,
                   inst_risk=None) -> Verdict:
        ci = company_info or {}
        fund_data = fund_data or {}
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
        gex_delta, gex_note = _gex_read(inst_risk)
        t = max(-1.0, min(1.0, t + gex_delta))
        t_detail = (getattr(tech_result, "detail", "") or "")
        if gex_note:
            t_detail = f"{t_detail.rstrip('. ')}. {gex_note}" if t_detail else gex_note
        steps.append(ReasoningStep(
            "Technical", _signal(t), t,
            f"Price action: {getattr(tech_result, 'trend', 'Neutral')}",
            t_detail))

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

        # ---- Risk (drawdown, Sharpe, vol, beta, options, credit) -----------
        # Skipped when there is no data at all: a 0.0 Neutral pillar would dilute
        # the composite with evidence that does not exist (the HIGH-1 pattern).
        r_score, r_parts = self._risk_read(risk_profile, fund_data, options_result, inst_risk)
        if r_parts:
            # Capitalise the first letter only: str.capitalize() would lowercase IV, P/C, CDS.
            r_text = "; ".join(r_parts)
            steps.append(ReasoningStep(
                "Risk", _signal(r_score), round(max(-1.0, min(1.0, r_score)), 2),
                "Risk profile",
                r_text[:1].upper() + r_text[1:] + "."))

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
        if sr_levels is None and hasattr(tech_result, "support_resistance"):
            sr_levels = tech_result.support_resistance
        v.catalysts = self._extract_catalysts(steps, news_result, macro_result)
        v.action_plan = self._build_action_plan(v, ci.get("price"), risk_profile, fund_data, sr_levels)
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

        beta = ci.get("beta")
        v.key_risks = []
        if beta and beta > 1.8:
            v.key_risks.append(f"High beta ({beta:.2f}) — amplified drawdowns in risk-off tape.")
        for s in bears:
            v.key_risks.append(f"{s.pillar}: {s.detail or s.headline}")

        v.thesis = (f"{name} ({ticker}): composite {v.composite_score:+.2f} → "
                    f"<b>{v.action}</b> at {v.confidence.lower()} confidence. "
                    f"{len(bulls)} bullish vs {len(bears)} cautionary pillars.")

        v.reasoning = " · ".join(f"{s.pillar} {s.signal} ({s.score:+.2f})" for s in steps)

    @staticmethod
    def _risk_read(risk_profile, fund_data, options_result=None, inst_risk=None):
        """Risk pillar: returns (score, parts). Empty parts = no data, step skipped."""
        score = 0.0
        parts = []

        if risk_profile is not None:
            md = getattr(risk_profile, "max_drawdown", None)
            if md is not None:
                if md > -0.15:
                    score += 0.2
                    parts.append(f"max drawdown of {md:.0%} is manageable")
                elif md > -0.30:
                    parts.append(f"max drawdown of {md:.0%} is moderate")
                else:
                    score -= 0.3
                    parts.append(f"max drawdown of {md:.0%} signals high volatility")

            # 3-year Sharpe is the primary quality signal; the 1-year figure is a
            # secondary modifier only (it punishes compounders correcting from a high).
            sharpe_3yr = getattr(risk_profile, "sharpe_3yr", None)
            sharpe_1yr = getattr(risk_profile, "sharpe_approx", None)
            sharpe = sharpe_3yr if sharpe_3yr is not None else sharpe_1yr
            label = "3yr Sharpe" if sharpe_3yr is not None else "Sharpe"
            if sharpe is not None:
                if sharpe > 1.0:
                    score += 0.3
                    parts.append(f"{label} of {sharpe:.2f} indicates excellent risk-adjusted returns")
                elif sharpe > 0.5:
                    score += 0.1
                    parts.append(f"{label} of {sharpe:.2f} is acceptable")
                elif sharpe > 0:
                    parts.append(f"{label} of {sharpe:.2f} is below average")
                else:
                    score -= 0.3
                    parts.append(f"negative {label} of {sharpe:.2f} — returns don't compensate for risk")
            if sharpe_3yr is not None and sharpe_1yr is not None and sharpe_1yr != sharpe_3yr:
                if sharpe_1yr < 0 and sharpe_3yr > 0:
                    score -= 0.10
                    parts.append(f"1yr Sharpe negative ({sharpe_1yr:.2f}) — recent correction drag")

            vol = getattr(risk_profile, "ann_volatility", None)
            if vol:
                if vol < 0.20:
                    parts.append(f"low annualized volatility ({vol:.0%})")
                elif vol < 0.35:
                    parts.append(f"moderate volatility ({vol:.0%})")
                else:
                    score -= 0.15
                    parts.append(f"high volatility ({vol:.0%})")

        beta = fund_data.get("beta")
        if beta:
            if beta > 1.5:
                score -= 0.1
                parts.append(f"high beta of {beta:.2f} amplifies market moves")
            elif beta < 0.7:
                score += 0.1
                parts.append(f"low beta of {beta:.2f} provides some defensiveness")

        if options_result is not None and not getattr(options_result, "error", None):
            iv_rank = getattr(options_result, "iv_rank", None)
            pc_oi = getattr(options_result, "put_call_oi_ratio", None)
            avg_iv = getattr(options_result, "avg_iv", None)
            rv = getattr(options_result, "realized_vol_30d", None)
            if iv_rank is not None:
                if iv_rank > 80:
                    score -= 0.10
                    parts.append(f"IV term rank {iv_rank:.0f}/100 — options pricing extreme uncertainty; poor time to buy")
                elif iv_rank < 25:
                    score += 0.08
                    parts.append(f"IV term rank {iv_rank:.0f}/100 — options cheap; low fear premium favours entry")
                else:
                    parts.append(f"IV term rank {iv_rank:.0f}/100 — options at normal levels")
            if pc_oi is not None:
                if pc_oi > 1.5:
                    score -= 0.08
                    parts.append(f"P/C OI ratio {pc_oi:.2f} — heavy put positioning signals institutional hedging")
                elif pc_oi < 0.5:
                    score += 0.05
                    parts.append(f"P/C OI ratio {pc_oi:.2f} — call-heavy; market leaning bullish")
            if avg_iv and rv and (avg_iv - rv) > 0.10:
                score -= 0.05
                parts.append(f"IV rich by {avg_iv - rv:.0%} over realized vol — options overpriced for buyers")

        cr = getattr(inst_risk, "credit", None)
        if cr is not None and not getattr(cr, "error", None):
            cds = getattr(cr, "cds_proxy_bps", None)
            coverage = getattr(cr, "interest_coverage", None)
            rating = getattr(cr, "credit_rating_proxy", "") or ""
            if cds is not None:
                if cds > 400:
                    score -= 0.15
                    parts.append(f"synthetic CDS ~{cds:.0f}bps ({rating}) — distressed credit profile")
                elif cds > 150:
                    score -= 0.05
                    parts.append(f"synthetic CDS ~{cds:.0f}bps ({rating}) — elevated credit risk")
                else:
                    score += 0.05
                    parts.append(f"synthetic CDS ~{cds:.0f}bps ({rating}) — healthy credit profile")
            if coverage is not None and coverage < 2.0:
                score -= 0.10
                parts.append(f"interest coverage {coverage:.1f}x — thin debt service margin")

        return score, parts

    @staticmethod
    def _extract_catalysts(steps, news, macro) -> list:
        out = []
        fund = next((s for s in steps if s.pillar == "Fundamental"), None)
        if fund and fund.score > 0.2:
            out.append("Earnings growth and margin expansion")
        if fund and "ROIC" in fund.detail and "value creation" in fund.detail.lower():
            out.append("Superior capital allocation (ROIC > WACC)")
        cycle = getattr(macro, "cycle", None)
        if cycle and getattr(cycle, "phase", "") in ("Recovery", "Expansion"):
            out.append(f"Macro tailwind — {cycle.phase} phase favors growth")
        if news is not None and getattr(news, "regulatory_count", 0) > 0:
            out.append("Regulatory developments (monitor closely)")
        tech = next((s for s in steps if s.pillar == "Technical"), None)
        if tech and tech.score > 0.2:
            out.append("Technical breakout / momentum confirmation")
        sector = next((s for s in steps if s.pillar == "Sector"), None)
        if sector and sector.score > 0.15:
            out.append("Sector rotation tailwinds")
        return out[:6]

    @staticmethod
    def _build_action_plan(v: Verdict, price, risk_profile, fund_data, sr_levels=None) -> str:
        action = v.action
        parts = []

        nearest_support = nearest_resistance = None
        if sr_levels and price:
            supports = sorted([l for l in sr_levels if l.kind == "support" and l.price < price],
                              key=lambda l: l.price, reverse=True)
            resistances = sorted([l for l in sr_levels if l.kind == "resistance" and l.price > price],
                                 key=lambda l: l.price)
            nearest_support = supports[0] if supports else None
            nearest_resistance = resistances[0] if resistances else None

        if action in ("STRONG BUY", "BUY"):
            if price:
                parts.append(f"**Entry**: Consider accumulating around ${price:.2f}. "
                             f"Scale in rather than chase; size to {v.confidence.lower()} confidence.")
            if nearest_support:
                parts.append(f"**Key support**: ${nearest_support.price:.2f} "
                             f"({nearest_support.strength}, {nearest_support.method}) — "
                             f"consider buying on pullbacks to this level.")
            # The book stop (ATR 2x, capped at 10%) — the same number the trade tab shows.
            stop = getattr(risk_profile, "suggested_stop", None) if risk_profile else None
            if stop and price:
                dist = (price - stop) / price * 100
                parts.append(f"**Stop-loss**: Place at ${stop:.2f} ({dist:.1f}% below entry, "
                             f"{risk_profile.stop_basis}).")
            if nearest_resistance:
                parts.append(f"**Near-term resistance**: ${nearest_resistance.price:.2f} "
                             f"({nearest_resistance.strength}) — watch for breakout above this level.")
            target = fund_data.get("target_mean_price")
            if target and price:
                parts.append(f"**Analyst target**: ${target:.2f} ({(target - price) / price:+.0%}).")
            if risk_profile and getattr(risk_profile, "position_sizes", None):
                ps = risk_profile.position_sizes[0]
                parts.append(f"**Position size**: ~{ps.shares} shares "
                             f"({ps.pct_of_portfolio:.1f}% of portfolio) using {ps.method}.")
            parts.append("**Timeframe**: Monitor for 3-6 months. Re-evaluate on earnings or macro shift.")

        elif action == "HOLD":
            parts.append("**No new position recommended** at current levels.")
            if nearest_support and nearest_resistance:
                parts.append(f"**Trading range**: ${nearest_support.price:.2f} (support) → "
                             f"${nearest_resistance.price:.2f} (resistance). "
                             f"A break above resistance is bullish; a break below support is bearish.")
            elif nearest_support:
                parts.append(f"**Key support**: ${nearest_support.price:.2f} — a break below triggers re-evaluation.")
            elif nearest_resistance:
                parts.append(f"**Key resistance**: ${nearest_resistance.price:.2f} — a break above could turn bullish.")
            parts.append("If already long, hold with a trailing stop to protect gains.")
            parts.append("Wait for a clearer signal from fundamentals or technicals before acting.")

        else:  # SELL / STRONG SELL
            parts.append("**Reduce or exit** existing positions.")
            if nearest_support:
                parts.append(f"**Key support**: ${nearest_support.price:.2f} — if this level breaks, "
                             f"expect accelerated downside.")
            if risk_profile and getattr(risk_profile, "stop_losses", None):
                parts.append("If holding, tighten stops aggressively.")
            parts.append("Re-evaluate only if fundamentals materially improve or governance concerns are resolved.")

        return " ".join(p for p in parts if p)
