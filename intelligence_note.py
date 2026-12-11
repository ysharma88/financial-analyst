"""Intelligence Note — a Bloomberg-Intelligence-style research synthesis engine.

WHAT THIS IS
------------
Bloomberg Intelligence's value is ~70% synthesis-and-curation, not proprietary
data: a BI analyst pulls audited financials, quality/forensic signals, peer
positioning and macro context, then WRITES a structured note — thesis, bull/bear,
the KPIs that actually move the name, catalysts, risk flags, and "what would
change my mind." This module does that composition.

It deliberately does NOT duplicate the existing ``synthesize_investment_thesis``
tool (which produces a 7-pillar buy/sell VERDICT). Instead it assembles the
research layers that verdict omits — audited EDGAR refdata (Phase A), the
Piotroski/Altman/Beneish quality scorecard, earnings-quality forensics, MD&A
deception NLP, and peer percentile positioning — and turns them into a *note*.

Two modes:
  * With ANTHROPIC_API_KEY: Claude writes the narrative, grounded strictly in the
    computed numbers passed to it (no free-floating claims).
  * Without a key: a deterministic template renders the same sections from the
    structured signals — degraded prose, identical data.

Every module call is best-effort: a failing layer is recorded in ``coverage``
and the note still renders from whatever resolved. Nothing here raises.

API:
    generate_note(ticker, account_size=100_000, use_ai=True) -> dict
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

try:  # so standalone runs get ANTHROPIC_API_KEY; a no-op if python-dotenv absent
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

logger = logging.getLogger(__name__)


# ── layer collectors (each best-effort; returns (data, ok, note)) ──────────────
def _safe(label: str, fn):
    try:
        return fn(), True, None
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("intelligence layer %s failed: %s", label, exc)
        return None, False, f"{type(exc).__name__}: {exc}"


def _gather(ticker: str, account_size: float) -> dict[str, Any]:
    """Run every research layer and collect structured signals + coverage map."""
    import data_fetcher
    f = data_fetcher.StockDataFetcher(ticker)
    info = f.info or {}
    sector = f.get_sector() or ""
    industry = f.get_industry() or ""
    company = f.get_company_name() or ticker
    inc = f.get_income_statement()
    bs = f.get_balance_sheet()
    cf = f.get_cashflow_statement()
    try:
        hist = f.get_history(period="1y")
    except Exception:
        hist = None
    _has_hist = hist is not None and len(hist) >= 20

    layers: dict[str, Any] = {}
    coverage: dict[str, Any] = {}

    def record(key, label, fn):
        data, ok, err = _safe(label, fn)
        layers[key] = data
        coverage[key] = {"ok": ok, "error": err}

    # 1. Phase-A audited refdata snapshot (EDGAR + yfinance, source-tagged)
    record("refdata", "refdata", lambda: __import__("market_data").MarketData(ticker).snapshot())
    # 2. quality scorecard (Piotroski / Altman / Beneish)
    record("quality", "quality", lambda: _quality(info, inc, bs, cf))
    # 3. earnings quality forensics (accruals / FCF conversion / SBC / dilution)
    record("earnings_quality", "earnings_quality",
           lambda: _earnings_quality(info, inc, bs, cf, f.get_earnings_history()))
    # 4. MD&A deception NLP + Loughran-McDonald (cached; heavy)
    record("forensic_nlp", "forensic_nlp", lambda: _forensic(ticker, layers.get("quality")))
    # 5. peer percentile positioning
    record("peers", "peers", lambda: _peers(ticker, info, sector))
    # 6. news sentiment
    record("sentiment", "sentiment", lambda: _sentiment(ticker, company))
    # 7. technical (price action / momentum / trend / support-resistance)
    if _has_hist:
        record("technical", "technical", lambda: _technical(hist))
    else:
        layers["technical"] = None
        coverage["technical"] = {"ok": False, "error": "insufficient price history"}
    # 8. options market (IV rank/premium, put-call skew, max pain)
    if _has_hist:
        record("options", "options", lambda: _options(ticker, hist))
    else:
        layers["options"] = None
        coverage["options"] = {"ok": False, "error": "insufficient price history"}
    # 9. corporate governance & red flags (ISS scores, insider, comp, short interest)
    insider_purchases = f.get_insider_purchases()
    record("governance", "governance",
           lambda: _governance(info, f.get_company_officers(), f.get_earnings_history(),
                               f.get_governance_scores(), insider_purchases))
    # 10. ownership flow — insider (Form 4 open-market) + institutional (13F) positioning
    price_now = f.get_current_price() or 0.0
    record("ownership", "ownership",
           lambda: _ownership(ticker, info=info, insider_purchases=insider_purchases,
                              institutional_holders=f.get_institutional_holders(),
                              price=price_now))
    # 11. earnings-call transcript NLP — management tone, guidance quality, Q&A evasiveness
    record("transcript", "transcript", lambda: _transcript(ticker))

    return {
        "ticker": ticker.upper(), "company": company, "sector": sector,
        "industry": industry, "price": price_now,
        "layers": layers, "coverage": coverage,
    }


def _quality(info, inc, bs, cf) -> dict:
    from quality_scores import QualityScorer
    q = QualityScorer().compute(info=info, income_stmt=inc, balance_sheet=bs, cashflow=cf)
    return {
        "piotroski_f": q.piotroski_f, "piotroski_label": q.piotroski_label,
        "altman_z": q.altman_z, "altman_zone": q.altman_zone,
        "beneish_m": q.beneish_m, "beneish_flag": q.beneish_flag,
    }


def _earnings_quality(info, inc, bs, cf, earnings_history) -> dict:
    from earnings_quality import EarningsQualityAnalyzer
    r = EarningsQualityAnalyzer().analyze(info=info, income_stmt=inc, balance_sheet=bs,
                                          cashflow=cf, earnings_history=earnings_history)
    # The analyzer's headline labels (HIGH QUALITY ... LOW QUALITY) are mapped onto
    # the Bullish/Neutral/Bearish trio this bundle has always exposed; the raw
    # label is kept as signal_label.
    _trio = {"HIGH QUALITY": "Bullish", "ABOVE AVERAGE": "Bullish",
             "LOW QUALITY": "Bearish", "BELOW AVERAGE": "Bearish"}
    trio = _trio.get(str(r.signal or "").upper(), "Neutral")
    _unset = ("—", "N/A", "")
    parts = [
        f"Sloan: {r.sloan_signal}" if r.sloan_signal not in _unset else None,
        f"FCF conversion: {r.fcf_conversion_signal}" if r.fcf_conversion_signal not in _unset else None,
        f"SBC: {r.sbc_signal}" if r.sbc_signal not in _unset else None,
    ]
    summary = getattr(r, "summary", None) or ("; ".join(p for p in parts if p) or r.signal)
    return {
        "overall_score": r.overall_score, "signal": trio, "signal_label": r.signal,
        "fcf_conversion_rate": r.fcf_conversion_rate, "fcf_conversion_signal": r.fcf_conversion_signal,
        "sloan_accruals_ratio": r.sloan_accruals_ratio, "sloan_signal": r.sloan_signal,
        "sbc_pct_fcf": r.sbc_pct_fcf, "sbc_signal": r.sbc_signal,
        "dilution_signal": r.dilution_signal,
        "avg_surprise_pct": r.avg_surprise_pct, "surprise_trend": r.surprise_trend,
        "quality_flags": r.quality_flags, "summary": summary,
    }


def _forensic(ticker, quality) -> dict:
    import forensic_nlp
    r = forensic_nlp.cached_analyze(ticker, quality_scores=quality)
    out: dict[str, Any] = {"error": r.error}
    if r.verdict:
        out.update({
            "verdict": r.verdict.verdict,
            "score": r.verdict.score,
            "confidence": getattr(r.verdict, "confidence", f"{r.verdict.score:.0f}/100"),
            "flags": r.verdict.flags,
            "summary": r.verdict.summary,
        })
    lm = getattr(r, "lm", None) or (r.verdict.lm_scores if r.verdict else None)
    if lm:
        pos = getattr(lm, "positive_ratio", 0.0) or 0.0
        neg = getattr(lm, "negative_ratio", 0.0) or 0.0
        out["lm"] = {
            "uncertainty": lm.uncertainty_ratio,
            "litigious": lm.litigious_ratio,
            "negative": neg,
            "positive": pos,
            "hedging": getattr(lm, "hedging_ratio", 0.0),
            "sentiment_net": getattr(lm, "sentiment_net", round(pos - neg, 4)),
            "deception_phrases": list(getattr(lm, "deception_phrases_found", []) or [])[:3],
        }
    if r.filing:
        out["filing"] = {"form": r.filing.form_type, "filed": r.filing.filed_date}
    if r.ai_analysis:
        out["ai_analysis"] = r.ai_analysis
    return out


def _peers(ticker, info, sector) -> dict:
    from peer_comps import PeerComparator
    r = PeerComparator().compare(subject_ticker=ticker, subject_info=info, sector=sector)
    if getattr(r, "error", None):
        return {"error": r.error}
    return {"sector": r.sector, "percentile_ranks": r.percentile_ranks, "medians": r.medians,
            "peer_count": len([p for p in r.peers if not p.is_subject]),
            "confidence": getattr(r, "confidence", "INSUFFICIENT"),
            "sample_sizes": getattr(r, "sample_sizes", {}),
            "suppressed_ranks": getattr(r, "suppressed", [])}


def _sentiment(ticker, company) -> dict:
    from news_sentiment import NewsSentimentAnalyzer
    r = NewsSentimentAnalyzer().analyze(ticker=ticker, company_name=company)
    return {"overall_sentiment": r.overall_sentiment, "sentiment_label": r.sentiment_label,
            "bullish": r.bullish_count, "bearish": r.bearish_count, "summary": r.summary}


def _technical(hist) -> dict:
    from technical_analysis import TechnicalAnalyzer
    ta = TechnicalAnalyzer()
    r = ta.analyze(hist)
    sr = [{"price": lvl.price, "kind": lvl.kind, "strength": lvl.strength}
          for lvl in (r.support_resistance or [])[:4]]
    score = round(r.overall_score, 3)
    signal = getattr(r, "signal", None) or (
        "BUY" if score >= 0.25 else "SELL" if score <= -0.25 else "HOLD"
    )
    indicators: dict[str, Any] = {}
    close = ta._close(hist)
    if close is not None:
        rsi = ta._rsi(close)
        if rsi is not None:
            indicators["RSI"] = round(rsi, 2)
        macd = ta._macd_hist(close)
        if macd is not None:
            indicators["MACD"] = round(macd, 4)
        if len(close) >= 50:
            indicators["SMA_50"] = round(float(close.rolling(50).mean().iloc[-1]), 2)
        if len(close) >= 200:
            indicators["SMA_200"] = round(float(close.rolling(200).mean().iloc[-1]), 2)
    return {
        "signal": signal,
        "trend": r.trend,
        "overall_score": score,
        "summary": getattr(r, "summary", None) or r.detail,
        "support_resistance": sr,
        "indicators": indicators,
        "components": r.components,
    }


def _options(ticker, hist) -> dict:
    from options_analysis import OptionsAnalyzer
    r = OptionsAnalyzer().analyze(ticker=ticker, history=hist)
    if getattr(r, "error", None):
        return {"error": r.error}
    return {"signal": r.signal, "summary": r.summary, "avg_iv": r.avg_iv,
            "iv_rank": r.iv_rank, "iv_percentile": r.iv_percentile,
            "iv_premium": r.iv_premium, "put_call_oi_ratio": r.put_call_oi_ratio,
            "put_call_vol_ratio": r.put_call_vol_ratio,
            "max_pain_price": r.max_pain_price, "nearest_expiry": r.nearest_expiry}


def _governance(info, officers, earnings_history, gov_scores, insider_purchases) -> dict:
    from governance_redflags import GovernanceAnalyzer
    info = info or {}
    r = GovernanceAnalyzer().analyze(
        info=info, company_officers=officers, earnings_history=earnings_history,
        governance_scores=gov_scores, insider_purchases=insider_purchases)
    default_sev = ("CRITICAL" if str(r.overall_risk_level).upper() in ("CRITICAL", "SEVERE")
                   else "HIGH" if str(r.overall_risk_level).upper() in ("HIGH", "ELEVATED")
                   else "MEDIUM")
    top = []
    for f in (r.red_flags or []):
        if isinstance(f, str):
            top.append({"category": "governance", "title": f, "severity": default_sev})
        else:
            sev = getattr(f, "severity", default_sev)
            if sev in ("CRITICAL", "HIGH", "MEDIUM"):
                top.append({"category": getattr(f, "category", "governance"),
                            "title": getattr(f, "title", str(f)), "severity": sev})
    top = top[:5]

    def _pct(val):
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return round(val * 100, 2) if val <= 1.0 else round(float(val), 2)
        return None

    insider_pct = getattr(r, "insider_ownership_pct", None)
    if insider_pct is None:
        insider_pct = _pct(info.get("heldPercentInsiders"))
    short_pct = getattr(r, "shares_short_pct", None)
    if short_pct is None:
        short_pct = _pct(info.get("shortPercentOfFloat"))
    summary = getattr(r, "summary", None) or (
        f"Risk {r.overall_risk_level} ({r.risk_score}/100)"
        + (f" — {len(top)} flag(s)" if top else " — no material flags")
    )
    return {
        "risk_score": r.risk_score,
        "risk_level": r.overall_risk_level,
        "summary": summary,
        "insider_ownership_pct": insider_pct,
        "shares_short_pct": short_pct,
        "mgmt_pay_pct": getattr(r, "mgmt_pay_pct", None),
        "red_flags": top,
        "positives": list(getattr(r, "positives", []) or []),
        "context": list(getattr(r, "context", []) or []),
    }


def _transcript(ticker) -> dict:
    # use_ai=False here: the note's own AI layer synthesizes across ALL signals,
    # so we only need the quantitative LM tone scores + rule signal per-layer
    # (avoids a nested per-layer LLM call and keeps one coherent narrative).
    import transcript_nlp
    r = transcript_nlp.analyze(ticker, use_ai=False)
    if r.get("error"):
        return {"error": r.get("note") or r["error"]}
    lm = r.get("lm_scores") or {}
    return {"period": r.get("period"), "date": r.get("date"), "source": r.get("source"),
            "signal": r.get("signal"), "has_qa": r.get("has_qa_section"),
            "uncertainty_ratio": lm.get("uncertainty_ratio"),
            "hedging_ratio": lm.get("hedging_ratio"),
            "sentiment_net": lm.get("sentiment_net"),
            "deception_phrases": lm.get("deception_phrases", []),
            "tone_shift": r.get("tone_shift")}


def _ownership(ticker, info=None, insider_purchases=None,
               institutional_holders=None, price: float = 0.0) -> dict:
    try:
        import ownership_flow
        r = ownership_flow.ownership_signal(ticker, lookback_days=180)
        ins = r.get("insider") or {}
        inst = r.get("institutional") or {}
        return {"summary": r.get("summary"),
                "insider_signal": ins.get("signal"),
                "open_market_buys": ins.get("open_market_buys"),
                "open_market_sells": ins.get("open_market_sells"),
                "insider_net_usd": ins.get("net_value_usd"),
                "notable": ins.get("notable", [])[:3],
                "institutional_ownership_pct": inst.get("institutional_ownership_pct"),
                "top_holders": [h.get("holder") for h in (inst.get("top_holders") or [])[:3]]}
    except ModuleNotFoundError as exc:
        logger.warning("ownership_flow not built: using yfinance-derived ownership (%s)", exc)

    # Fallback when optional ownership_flow module is absent: derive the same
    # schema from yfinance info, insider_purchases, and institutional_holders.
    info = info or {}
    buys = sells = None
    net_shares = None
    if insider_purchases is not None and hasattr(insider_purchases, "columns") and len(insider_purchases) > 0:
        label_col = insider_purchases.columns[0]
        def _extract_row(prefix: str, col: str):
            if col not in insider_purchases.columns:
                return None
            rows = insider_purchases[insider_purchases[label_col].astype(str).str.startswith(prefix)]
            if len(rows) == 0:
                return None
            try:
                v = rows[col].iloc[0]
                return float(v) if v == v else None  # NaN check
            except (TypeError, ValueError):
                return None

        b_trans = _extract_row("Purchases", "Trans")
        s_trans = _extract_row("Sales", "Trans")
        buys = int(b_trans) if b_trans is not None else None
        sells = int(s_trans) if s_trans is not None else None
        net_shares = _extract_row("Net Shares Purchased", "Shares")

    net_usd = round(net_shares * price, 2) if (net_shares is not None and price) else None
    if net_shares is not None:
        insider_signal = ("Net Buying" if net_shares > 0 else
                          "Net Selling" if net_shares < 0 else "Neutral")
    else:
        insider_signal = None

    inst_pct = info.get("heldPercentInstitutions")
    if isinstance(inst_pct, (int, float)) and not isinstance(inst_pct, bool):
        inst_pct = round(inst_pct * 100, 1) if inst_pct <= 1.0 else round(float(inst_pct), 1)
    else:
        inst_pct = None

    top_holders: list[str] = []
    if institutional_holders is not None and hasattr(institutional_holders, "columns") and len(institutional_holders) > 0:
        holder_col = "Holder" if "Holder" in institutional_holders.columns else institutional_holders.columns[0]
        top_holders = [str(h) for h in institutional_holders[holder_col].dropna().head(3).tolist()]

    parts = []
    if insider_signal:
        parts.append(f"Insider {insider_signal}")
    if inst_pct is not None:
        parts.append(f"Institutional {inst_pct:.1f}%")
    return {
        "summary": "; ".join(parts) if parts else "Ownership data unavailable",
        "insider_signal": insider_signal,
        "open_market_buys": buys,
        "open_market_sells": sells,
        "insider_net_usd": net_usd,
        "notable": [],
        "institutional_ownership_pct": inst_pct,
        "top_holders": top_holders,
    }


# ── sector KPI map — the 'BI <industry>' curation seed ─────────────────────────
# The metrics that actually move each sector. Extend freely.
_SECTOR_KPIS: dict[str, list[str]] = {
    "Technology": ["Revenue growth YoY", "Operating margin", "R&D as % of revenue",
                   "FCF conversion", "Stock-based comp as % of revenue", "Net dollar retention (if SaaS)"],
    "Semiconductors": ["Book-to-bill", "Gross margin", "Inventory days", "Capex intensity",
                       "Data-center vs. consumer mix", "HBM/advanced-node pricing"],
    "Consumer Cyclical": ["Same-store sales", "Gross margin", "Inventory turns",
                          "Traffic vs. ticket", "Input-cost (oil/freight) exposure"],
    "Financial Services": ["Net interest margin", "Efficiency ratio", "ROTCE",
                           "Credit provisions / NPLs", "Deposit beta"],
    "Healthcare": ["Pipeline / patent cliff", "R&D productivity", "Pricing power",
                   "Payer mix", "Regulatory (FDA) catalysts"],
    "Communication Services": ["DAU/MAU growth", "ARPU", "Ad-load / pricing",
                               "Content spend", "Engagement / churn"],
    "Energy": ["Production growth", "Breakeven price", "Reserve replacement",
               "Capex discipline", "Free-cash-flow at strip"],
}


def _sector_kpis(sector: str, industry: str = "") -> list[str]:
    # Prefer the more-specific industry string (e.g. "Semiconductors") over the
    # broad sector ("Technology") so a chip name gets book-to-bill, not SaaS NDR.
    for haystack in (industry, sector):
        for key, kpis in _SECTOR_KPIS.items():
            if key.lower() in (haystack or "").lower():
                return kpis
    return ["Revenue growth YoY", "Operating margin", "FCF conversion",
            "Balance-sheet quality (Altman)", "Valuation vs. peers"]


# ── narrative synthesis ────────────────────────────────────────────────────────
def _ai_note(bundle: dict) -> Optional[dict]:
    """Have the configured LLM write the BI-style note, grounded in the signals.

    Engine-agnostic: routes through the llm_provider seam, so whichever provider
    is configured (Anthropic, OpenAI, or an OpenAI-compatible local/third-party
    endpoint) writes the prose. Returns None when no engine is configured — the
    caller then falls back to the deterministic template.
    """
    import json
    try:
        import llm_provider
    except Exception:
        return None
    if not llm_provider.active_provider():
        return None
    L = bundle["layers"]
    contra = bundle.get("contradiction") or {}
    system = ("You are a senior Bloomberg-Intelligence-style equity analyst. You write "
              "concise, decision-useful research notes grounded strictly in the data given. "
              "You never invent numbers; where a data layer is missing you say so. Your "
              "highest-value skill is spotting when signals DISAGREE — when the tape fights "
              "the fundamentals, or management's words undercut their numbers — and telling "
              "the reader plainly what the disagreement means for the decision.")
    prompt = f"""Write a research note for {bundle['company']} ({bundle['ticker']}), sector {bundle['sector']}.

Ground EVERY claim in the computed signals below. Audited figures come from SEC EDGAR;
market data from yfinance — note provenance where it matters.

CROSS-SIGNAL CONTRADICTION MAP (the pre-computed meta-layer — USE THIS to lead the note):
{json.dumps(contra, indent=2, default=str)[:2500]}

COMPUTED SIGNALS (JSON):
{json.dumps(L, indent=2, default=str)[:6000]}

SECTOR KPIs THAT MOVE THIS NAME: {', '.join(_sector_kpis(bundle['sector'], bundle.get('industry','')))}

Write these sections, tight and specific (total under 750 words):
0. SIGNAL ALIGNMENT (LEAD WITH THIS — 2-3 sentences: state the overall alignment verdict, then name the single most important CONTRADICTION from the map above and what it means. If signals are aligned, say so and call it high-conviction. This is the most valuable part of the note — do not skip or bury it.)
1. THESIS (2-3 sentences: what this company is and the core investment question)
2. BULL CASE (2-3 bullets, each tied to a signal)
3. BEAR CASE (2-3 bullets, each tied to a signal)
4. QUALITY & FORENSICS READ (1-2 sentences on Piotroski/Altman/Beneish + earnings quality — is reported profit real?)
5. TECHNICAL & TIMING (1-2 sentences: the 'technical' signal, trend vs 50/200-day, RSI/MACD posture, key support/resistance — does the tape confirm or fight the fundamental thesis? Distinguish thesis from entry timing.)
6. OPTIONS & POSITIONING (1-2 sentences from the 'options' layer: is implied vol rich or cheap [iv_rank/iv_premium], and what does put/call skew imply about how the market is positioned into catalysts?)
7. GOVERNANCE & RED FLAGS (1-2 sentences from the 'governance' layer: risk_level/score, any HIGH/CRITICAL red flags, insider ownership, short interest — does governance quality match the financial quality?)
8. OWNERSHIP FLOW (1-2 sentences from the 'ownership' layer: insider open-market buying vs selling [distinguish real open-market P/S from routine grants/gifts], net insider $, and institutional ownership %/top holders — is smart money accumulating or distributing?)
9. EARNINGS-CALL TONE (1-2 sentences from the 'transcript' layer: management tone [uncertainty/hedging ratios], and whether tone shifted from prepared remarks to Q&A [tone_shift] — do the words on the call CONFIRM or UNDERCUT the reported numbers? If the layer is unavailable, say so in half a sentence.)
10. KPIs TO WATCH (the 3-4 sector metrics that will confirm/break the thesis)
11. CATALYSTS (near-term events that move the name)
12. WHAT WOULD CHANGE MY MIND (the 2 things that would flip the thesis)

Return ONLY the note text with those section headers."""
    text = llm_provider.complete(prompt, system=system, max_tokens=1800, temperature=0.3)
    if not text:
        return None
    return {"note": text, "engine": llm_provider.describe()}


def _template_note(bundle: dict) -> dict:
    """Deterministic fallback note — same sections, rendered from signals."""
    L = bundle["layers"]
    q = L.get("quality") or {}
    eq = L.get("earnings_quality") or {}
    fn = L.get("forensic_nlp") or {}
    pr = (L.get("peers") or {}).get("percentile_ranks") or {}
    snt = L.get("sentiment") or {}
    rd = (L.get("refdata") or {}).get("values") or {}

    def line(label, val):
        return f"- {label}: {val}" if val is not None else None

    bull, bear = [], []
    if q.get("piotroski_f") is not None:
        (bull if q["piotroski_f"] >= 7 else bear).append(
            f"Piotroski F-Score {q['piotroski_f']}/9 ({q.get('piotroski_label','')})")
    if q.get("altman_z") is not None:
        (bull if q["altman_z"] > 2.99 else bear).append(
            f"Altman Z {q['altman_z']:.2f} — {q.get('altman_zone','')}")
    if q.get("beneish_flag"):
        bear.append("Beneish M-Score flags possible earnings manipulation")
    if eq.get("signal"):
        _eq_sig = str(eq["signal"]).upper()
        if any(w in _eq_sig for w in ("GOOD", "HIGH", "BULLISH")):
            bull.append(f"Earnings quality: {eq['signal']} — {eq.get('summary','')[:120]}")
        elif any(w in _eq_sig for w in ("POOR", "LOW", "BEARISH")):
            bear.append(f"Earnings quality: {eq['signal']} — {eq.get('summary','')[:120]}")
    if snt.get("sentiment_label"):
        (bull if snt.get("overall_sentiment", 0) > 0 else bear).append(
            f"News sentiment {snt['sentiment_label']} ({snt.get('bullish',0)}↑/{snt.get('bearish',0)}↓)")

    tech = L.get("technical") or {}
    opt = L.get("options") or {}
    gov = L.get("governance") or {}
    if tech.get("signal"):
        _ts = tech.get("overall_score", 0)
        if _ts > 0.2:
            bull.append(f"Technical signal {tech['signal']} (score {_ts})")
        elif _ts < -0.2:
            bear.append(f"Technical signal {tech['signal']} (score {_ts})")
    if str(gov.get("risk_level", "")).upper() in ("HIGH", "CRITICAL", "ELEVATED", "SEVERE"):
        bear.append(f"Governance risk {gov['risk_level']} ({gov.get('risk_score')}/100) — "
                    f"{(gov.get('red_flags') or [{}])[0].get('title','see flags')}")
    own = L.get("ownership") or {}
    if (own.get("open_market_buys") or 0) >= 2 and (own.get("insider_net_usd") or 0) > 0:
        bull.append(f"Insider open-market buying (net ${own.get('insider_net_usd',0):,.0f})")
    elif (own.get("insider_net_usd") or 0) < 0 and (own.get("open_market_buys") or 0) == 0 \
            and (own.get("open_market_sells") or 0) >= 3:
        bear.append(f"Heavy insider selling, no buys (net ${own.get('insider_net_usd',0):,.0f})")
    tr = L.get("transcript") or {}
    if tr.get("signal") and "caution" in str(tr["signal"]).lower():
        bear.append(f"Earnings-call tone: {tr['signal']}")

    def _tech_line():
        if not tech.get("signal"):
            return "Technical layer unavailable."
        ind = tech.get("indicators") or {}
        bits = [f"Signal {tech['signal']} (score {tech.get('overall_score')})."]
        if ind.get("RSI") is not None:
            bits.append(f"RSI {ind['RSI']:.0f}.")
        if ind.get("SMA_50") is not None and ind.get("SMA_200") is not None:
            posture = "above" if bundle["price"] > (ind["SMA_200"] or 0) else "below"
            bits.append(f"Price {posture} 200-day.")
        sr = tech.get("support_resistance") or []
        if sr:
            lv = sr[0]
            bits.append(f"Nearest {lv['kind']} ~${lv['price']:.2f} ({lv['strength']}).")
        return " ".join(bits)

    def _opt_line():
        if not opt or opt.get("error"):
            return "Options layer unavailable (no listed options or thin chain)."
        bits = [f"Options read: {opt.get('signal','Neutral')}."]
        if opt.get("iv_rank") is not None:
            bits.append(f"IV term rank {opt['iv_rank']:.0f}/100 "
                        f"({'rich' if opt['iv_rank'] > 60 else 'cheap' if opt['iv_rank'] < 30 else 'mid'}).")
        if opt.get("iv_premium") is not None:
            bits.append(f"IV−RV {opt['iv_premium']:+.2f}.")
        if opt.get("put_call_oi_ratio") is not None:
            pc = opt["put_call_oi_ratio"]
            bits.append(f"Put/call OI {pc:.2f} ({'defensive' if pc > 1 else 'bullish-tilted'}).")
        if opt.get("max_pain_price") is not None:
            bits.append(f"Max pain ${opt['max_pain_price']:.2f}.")
        return " ".join(bits)

    def _own_line():
        if not own or (not own.get("insider_signal") and own.get("institutional_ownership_pct") is None):
            return "Ownership-flow layer unavailable."
        bits = []
        if own.get("insider_signal"):
            bits.append(f"Insider: {own['insider_signal']} "
                        f"({own.get('open_market_buys',0)} buys / {own.get('open_market_sells',0)} sells, "
                        f"net ${own.get('insider_net_usd',0):,.0f}, 180d).")
        notable = own.get("notable") or []
        if notable:
            n = notable[0]
            bits.append(f"Largest: {n.get('owner')} {n.get('action')} ${n.get('value',0):,.0f}.")
        if own.get("institutional_ownership_pct") is not None:
            th = ", ".join(own.get("top_holders") or [])
            bits.append(f"Institutional ownership {own['institutional_ownership_pct']:.0f}%"
                        + (f" (top: {th})." if th else "."))
        return " ".join(bits)

    def _tr_line():
        if not tr or tr.get("error"):
            return "Earnings-call transcript unavailable (set FMP_API_KEY to enable)."
        bits = [f"Call {tr.get('period','')}: {tr.get('signal','tone scored')}."]
        if tr.get("uncertainty_ratio") is not None:
            bits.append(f"Uncertainty {tr['uncertainty_ratio']:.1%}, hedging {tr.get('hedging_ratio',0):.1%}.")
        ts = tr.get("tone_shift") or {}
        if ts.get("uncertainty_delta_qa") is not None:
            d = ts["uncertainty_delta_qa"]
            bits.append(f"Q&A vs prepared: uncertainty {d:+.1%} "
                        f"({'more evasive unscripted' if d > 0.005 else 'consistent'}).")
        dp = tr.get("deception_phrases") or []
        if dp:
            bits.append("Phrases: " + ", ".join(dp[:3]) + ".")
        return " ".join(bits)

    def _gov_line():
        if not gov.get("risk_level"):
            return "Governance layer unavailable."
        bits = [f"Governance risk {gov['risk_level']} ({gov.get('risk_score')}/100)."]
        if gov.get("insider_ownership_pct") is not None:
            bits.append(f"Insider ownership {gov['insider_ownership_pct']:.1f}%.")
        if gov.get("shares_short_pct") is not None:
            bits.append(f"Short interest {gov['shares_short_pct']:.1f}%.")
        flags = gov.get("red_flags") or []
        if flags:
            bits.append("Flags: " + "; ".join(f"{f['severity']} {f['title']}" for f in flags[:3]) + ".")
        else:
            bits.append("No material red flags.")
        return " ".join(bits)

    def _align_section():
        c = bundle.get("contradiction") or {}
        al = c.get("alignment") or {}
        if not al:
            return "SIGNAL ALIGNMENT\nMeta-layer unavailable."
        lines = [al.get("verdict", "")]
        for t in (c.get("contradictions") or [])[:3]:
            lines.append(f"- [{t['severity']}] {t['tension']}: {t['read']}")
        if not c.get("contradictions"):
            lines.append(f"- No material tensions — {al.get('bullish',0)} bullish / "
                         f"{al.get('bearish',0)} bearish / {al.get('neutral',0)} neutral signals.")
        return "SIGNAL ALIGNMENT\n" + "\n".join(l for l in lines if l)

    sections = [
        _align_section(),
        f"THESIS\n{bundle['company']} ({bundle['ticker']}) — {bundle['sector']}. "
        f"Last ${bundle['price']:.2f}. Core question: is reported quality durable at the current multiple?",
        "BULL CASE\n" + ("\n".join(f"- {b}" for b in bull) or "- (insufficient positive signals resolved)"),
        "BEAR CASE\n" + ("\n".join(f"- {b}" for b in bear) or "- (no material red flags resolved)"),
        "QUALITY & FORENSICS READ\n" + " ".join(filter(None, [
            f"Piotroski {q.get('piotroski_f')}/9." if q.get("piotroski_f") is not None else None,
            f"Altman {q.get('altman_z'):.2f} ({q.get('altman_zone','')})." if q.get("altman_z") is not None else None,
            f"Forensic verdict: {fn.get('verdict')} ({fn.get('confidence')})." if fn.get("verdict") else None,
            f"MD&A: {fn.get('summary','')[:160]}" if fn.get("summary") else None,
        ]) or "Quality layers unavailable."),
        "TECHNICAL & TIMING\n" + _tech_line(),
        "OPTIONS & POSITIONING\n" + _opt_line(),
        "GOVERNANCE & RED FLAGS\n" + _gov_line(),
        "OWNERSHIP FLOW\n" + _own_line(),
        "EARNINGS-CALL TONE\n" + _tr_line(),
        "KPIs TO WATCH\n" + "\n".join(f"- {k}" for k in _sector_kpis(bundle["sector"], bundle.get("industry",""))),
        "CATALYSTS\n- Next earnings print (confirm/deny the quality trend)\n"
        "- Sector/macro read-through (see regime + macro tools)",
        "WHAT WOULD CHANGE MY MIND\n"
        "- A break in the quality trend (Piotroski/accruals deteriorating for 2+ periods)\n"
        "- Altman crossing into a lower zone or a Beneish manipulation flag turning on",
    ]
    return {"note": "\n\n".join(sections), "engine": "deterministic-template"}


def generate_note(ticker: str, account_size: float = 100_000.0,
                  use_ai: bool = True) -> dict[str, Any]:
    """Produce a Bloomberg-Intelligence-style research note for one ticker.

    Orchestrates the research layers (refdata, quality, earnings-quality,
    forensic NLP, peers, sentiment, technical, options, governance), then writes
    a structured note — via the configured LLM when available, else a
    deterministic template. Never raises.
    """
    bundle = _gather(ticker, account_size)
    # Meta-layer: reduce every resolved layer to a stance and surface where they
    # disagree. This is the note's headline differentiator — computed before the
    # narrative so the writer can LEAD with the sharpest tension.
    try:
        import contradiction
        bundle["contradiction"] = contradiction.detect(bundle["layers"], price=bundle.get("price"))
    except Exception as exc:
        logger.debug("contradiction meta-layer failed: %s", exc)
        bundle["contradiction"] = None

    note = (_ai_note(bundle) if use_ai else None) or _template_note(bundle)

    resolved = [k for k, v in bundle["coverage"].items() if v["ok"]]
    failed = {k: v["error"] for k, v in bundle["coverage"].items() if not v["ok"]}
    rd = bundle["layers"].get("refdata") or {}
    return {
        "ticker": bundle["ticker"], "company": bundle["company"],
        "sector": bundle["sector"], "price": bundle["price"],
        "fiscal_year": rd.get("fiscal_year"),
        "sector_kpis": _sector_kpis(bundle["sector"], bundle.get("industry", "")),
        "note": note["note"], "note_engine": note["engine"],
        "contradiction": bundle.get("contradiction"),
        "signals": bundle["layers"],
        "coverage": {"resolved": resolved, "failed": failed,
                     "layers_ok": len(resolved), "layers_total": len(bundle["coverage"])},
        "disclaimer": "Research synthesis from public/audited data. Not investment advice.",
    }


if __name__ == "__main__":
    import json, sys
    t = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    ai = "--no-ai" not in sys.argv
    out = generate_note(t, use_ai=ai)
    print(f"\n{'='*70}\n{out['company']} ({out['ticker']}) — {out['sector']} — FY{out.get('fiscal_year')}\n"
          f"layers: {out['coverage']['layers_ok']}/{out['coverage']['layers_total']} "
          f"| engine: {out['note_engine']}\n{'='*70}\n")
    print(out["note"])
    if out["coverage"]["failed"]:
        print("\n[failed layers]", json.dumps(out["coverage"]["failed"], indent=2))
