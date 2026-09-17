"""Forensic NLP — EDGAR MD&A linguistic analysis (Loughran-McDonald lexicon).

Rebuilt 2026-09-14 to the app.py interface:
    forensic_nlp.cached_analyze(ticker, quality_scores) -> ForensicResult
app.py reads:  getattr(forensic, "error"), "verdict", "filing", "ai_analysis"
    verdict:  .verdict (Clean/Watch/Red Flag/Critical) .score (0-100) .summary
              .flags (list) .lm_scores (obj with *_ratio floats)
    filing:   .form_type .period .filed_date .word_count

Method: pull the most recent 10-K/10-Q MD&A section from SEC EDGAR (free, no key,
just a descriptive User-Agent per SEC fair-access policy), score it against a
compact Loughran-McDonald financial sentiment lexicon, and combine the linguistic
read with the quality_scores dict (Beneish/Altman/Piotroski) already computed
upstream. If EDGAR is unreachable, return .error so the UI degrades cleanly
rather than fabricating a verdict.

"math decides, model explains" — LM ratios + Beneish are deterministic; the
optional ai_analysis narrative is only populated if an LLM provider is active.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional


# ── compact Loughran-McDonald lexicon (representative subset) ─────────────────
_LM = {
    "negative": {
        "loss", "losses", "adverse", "adversely", "decline", "declined", "declines",
        "deficit", "deteriorate", "deteriorated", "impairment", "impaired", "litigation",
        "default", "downturn", "weakness", "weaknesses", "shortfall", "unfavorable",
        "restructuring", "writedown", "write-down", "delinquent", "bankruptcy",
        "discontinued", "termination", "breach", "penalties", "damages", "lawsuit",
    },
    "positive": {
        "growth", "improved", "improvement", "strong", "strength", "gains", "gain",
        "profitable", "profitability", "efficient", "efficiencies", "opportunity",
        "opportunities", "favorable", "record", "outperform", "leading", "innovation",
        "expansion", "exceeded", "robust",
    },
    "uncertainty": {
        "may", "could", "might", "risk", "risks", "uncertain", "uncertainty",
        "uncertainties", "approximate", "approximately", "assume", "assumption",
        "assumptions", "contingent", "depend", "depends", "fluctuate", "possible",
        "probable", "estimate", "estimates", "believe", "believes", "volatility",
    },
    "litigious": {
        "litigation", "plaintiff", "defendant", "settlement", "damages", "claim",
        "claims", "lawsuit", "court", "regulatory", "subpoena", "indemnify",
        "indemnification", "compliance", "statute", "enforcement", "jurisdiction",
    },
    "hedging": {
        "may", "might", "could", "possibly", "generally", "typically", "somewhat",
        "approximately", "believe", "expect", "anticipate", "estimate", "intend",
        "seek", "should", "tend", "likely", "appear", "suggest",
    },
}

# benchmark ratios (%) roughly typical for large-cap filings
_BENCH = {"uncertainty": 2.8, "litigious": 1.2, "negative": 1.8, "positive": 1.5, "hedging": 2.5}

_HEADERS = {"User-Agent": "financial-analyst research contact@example.com"}


@dataclass
class LMScores:
    uncertainty_ratio: float = 0.0
    litigious_ratio: float = 0.0
    negative_ratio: float = 0.0
    positive_ratio: float = 0.0
    hedging_ratio: float = 0.0


@dataclass
class Filing:
    form_type: str = "N/A"
    period: str = "N/A"
    filed_date: str = "N/A"
    word_count: int = 0


@dataclass
class ForensicVerdict:
    verdict: str = "Clean"           # Clean / Watch / Red Flag / Critical
    score: float = 0.0               # 0 (clean) .. 100 (critical)
    summary: str = ""
    flags: list = field(default_factory=list)
    lm_scores: Optional[LMScores] = None


@dataclass
class ForensicResult:
    verdict: Optional[ForensicVerdict] = None
    filing: Optional[Filing] = None
    ai_analysis: Optional[str] = None
    error: Optional[str] = None


def _edgar_latest_filing(ticker: str) -> Optional[dict]:
    """Return {'form','period','filed','text'} for the latest 10-K/10-Q, or None."""
    import requests

    # ticker -> CIK
    try:
        tk = requests.get("https://www.sec.gov/files/company_tickers.json",
                          headers=_HEADERS, timeout=8).json()
    except Exception:
        return None
    cik = None
    for row in tk.values():
        if row.get("ticker", "").upper() == ticker.upper():
            cik = str(row["cik_str"]).zfill(10)
            break
    if not cik:
        return None

    try:
        subs = requests.get(f"https://data.sec.gov/submissions/CIK{cik}.json",
                            headers=_HEADERS, timeout=8).json()
    except Exception:
        return None
    recent = subs.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    for i, form in enumerate(forms):
        if form in ("10-K", "10-Q"):
            acc = recent["accessionNumber"][i].replace("-", "")
            doc = recent["primaryDocument"][i]
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{doc}"
            try:
                html = requests.get(url, headers=_HEADERS, timeout=12).text
            except Exception:
                return None
            text = re.sub(r"<[^>]+>", " ", html)
            text = re.sub(r"&[a-z]+;", " ", text)
            text = re.sub(r"\s+", " ", text)
            return {
                "form": form,
                "period": recent.get("reportDate", [""] * (i + 1))[i],
                "filed": recent.get("filingDate", [""] * (i + 1))[i],
                "text": text,
            }
    return None


def _score_text(text: str) -> LMScores:
    words = re.findall(r"[a-z][a-z\-]+", text.lower())
    n = max(1, len(words))
    counts = {cat: 0 for cat in _LM}
    lex = {w: [c for c in _LM if w in _LM[c]] for w in set(words)}
    for w in words:
        for c in lex.get(w, ()):
            counts[c] += 1
    return LMScores(
        uncertainty_ratio=counts["uncertainty"] / n,
        litigious_ratio=counts["litigious"] / n,
        negative_ratio=counts["negative"] / n,
        positive_ratio=counts["positive"] / n,
        hedging_ratio=counts["hedging"] / n,
    ), n


def cached_analyze(ticker: str = "", quality_scores: Optional[dict] = None) -> ForensicResult:
    quality_scores = quality_scores or {}
    filing_data = None
    try:
        filing_data = _edgar_latest_filing(ticker)
    except Exception as e:
        return ForensicResult(error=f"EDGAR fetch failed: {e}")
    if not filing_data:
        return ForensicResult(error="No recent 10-K/10-Q found on EDGAR.")

    lm, n = _score_text(filing_data["text"])
    filing = Filing(
        form_type=filing_data["form"],
        period=filing_data["period"] or "N/A",
        filed_date=filing_data["filed"] or "N/A",
        word_count=n,
    )

    flags = []
    score = 0.0
    # linguistic red flags (ratio vs benchmark, in %)
    if lm.uncertainty_ratio * 100 > _BENCH["uncertainty"] * 1.4:
        flags.append(f"Elevated uncertainty language ({lm.uncertainty_ratio*100:.2f}%)")
        score += 18
    if lm.litigious_ratio * 100 > _BENCH["litigious"] * 1.5:
        flags.append(f"High litigious tone ({lm.litigious_ratio*100:.2f}%)")
        score += 15
    if lm.negative_ratio * 100 > _BENCH["negative"] * 1.4:
        flags.append(f"Negative-tone skew ({lm.negative_ratio*100:.2f}%)")
        score += 15
    if lm.hedging_ratio * 100 > _BENCH["hedging"] * 1.4:
        flags.append(f"Heavy hedging language ({lm.hedging_ratio*100:.2f}%)")
        score += 10

    # cross-check against quantitative forensics from quality_scores
    beneish = quality_scores.get("beneish_m")
    if isinstance(beneish, (int, float)) and beneish > -1.78:
        flags.append(f"Beneish M-score {beneish:.2f} above -1.78 (manipulation risk)")
        score += 25
    altman = quality_scores.get("altman_z")
    if isinstance(altman, (int, float)) and altman < 1.81:
        flags.append(f"Altman Z {altman:.2f} in distress zone")
        score += 20

    score = min(100.0, score)
    verdict_label = ("Critical" if score >= 70 else "Red Flag" if score >= 45 else
                     "Watch" if score >= 20 else "Clean")
    summary = (f"{filing.form_type} filed {filing.filed_date}: "
               + (f"{len(flags)} forensic flag(s). " if flags else "no material linguistic flags. ")
               + f"Concern score {score:.0f}/100.")

    verdict = ForensicVerdict(verdict=verdict_label, score=score, summary=summary,
                              flags=flags, lm_scores=lm)

    result = ForensicResult(verdict=verdict, filing=filing, ai_analysis=None, error=None)

    # optional LLM narrative — only if a provider is active (vendor-agnostic seam)
    try:
        import llm_provider
        if llm_provider.active_provider():
            prompt = (f"In 3 sentences, interpret this MD&A forensic read for {ticker}: "
                      f"verdict {verdict_label}, flags: {flags or 'none'}.")
            result.ai_analysis = llm_provider.complete(prompt)
    except Exception:
        pass

    return result
