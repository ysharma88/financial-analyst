"""Earnings-call transcript NLP — the 'management tone & guidance' seam.

WHY THIS EXISTS
---------------
Bloomberg's biggest robustness edge over a numbers-only model is *the words*:
management tone on the earnings call, how specific (or evasive) the guidance is,
what they dodge in Q&A. The audited financials tell you what happened; the call
tells you what management believes and how confidently. This module scores that.

It complements forensic_nlp.py (which scores the written MD&A in the 10-K) by
scoring the *spoken* earnings call — the same Loughran-McDonald lexicon plus an
LLM synthesis of tone, guidance quality, and Q&A evasiveness.

TRANSCRIPT SOURCE (pluggable, honest about cost)
------------------------------------------------
There is no free, authoritative full-transcript API. This module uses Financial
Modeling Prep (FMP) as the source when FMP_API_KEY is set (the same key already
in .env.example). Without a key it degrades gracefully: returns a clear
"no transcript source configured" note rather than failing. Add other sources
(Quartr, API Ninjas, a local file) by adding a fetcher to _SOURCES.

ENGINE-AGNOSTIC
---------------
The narrative synthesis routes through llm_provider (Anthropic / OpenAI / any
OpenAI-compatible endpoint), never a hardcoded SDK — consistent with the rest of
the app. Without an LLM it still returns the quantitative LM tone scores.

API:
    fetch_transcript(ticker, quarter=None, year=None) -> dict | None
    analyze(ticker, quarter=None, year=None, use_ai=True) -> dict
"""
from __future__ import annotations

import json
import logging
import os
import urllib.request
from typing import Any, Optional

logger = logging.getLogger(__name__)

# FMP retired the /api/v3/ endpoints for accounts created after 2025-08-31
# (they now 403 "Legacy Endpoint"). Current API lives under /stable/. NOTE the
# full-transcript endpoint is a PAID feature — a valid free-tier key returns
# 402 "Restricted Endpoint". _fetch_fmp handles that by returning None (the
# layer degrades to "no_transcript"), so the seam is correct the moment the
# plan is upgraded or another source in _SOURCES supplies the text.
_FMP_TRANSCRIPT_URL = ("https://financialmodelingprep.com/stable/"
                       "earning-call-transcript?symbol={ticker}&apikey={key}")
_FMP_TRANSCRIPT_Q_URL = ("https://financialmodelingprep.com/stable/"
                         "earning-call-transcript?symbol={ticker}&quarter={q}&year={y}&apikey={key}")


def _http_json(url: str, timeout: int = 20) -> Optional[Any]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "financial-analyst/1.0",
                                                   "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as exc:
        logger.debug("transcript HTTP failed (%s): %s", url, exc)
        return None


def _fetch_fmp(ticker: str, quarter: Optional[int], year: Optional[int]) -> Optional[dict]:
    key = os.getenv("FMP_API_KEY", "").strip()
    if not key:
        return None
    if quarter and year:
        url = _FMP_TRANSCRIPT_Q_URL.format(ticker=ticker.upper(), q=quarter, y=year, key=key)
    else:
        url = _FMP_TRANSCRIPT_URL.format(ticker=ticker.upper(), key=key)
    data = _http_json(url)
    # stable endpoint may return a bare object or a list; a paywalled key yields
    # a dict with an "Error Message" (402/403) which _http_json passes through.
    if isinstance(data, dict):
        if data.get("Error Message") or data.get("error"):
            return None
        data = [data]
    if not data or not isinstance(data, list) or not data:
        return None
    row = data[0] if isinstance(data[0], dict) else {}
    # field naming differs across FMP tiers/versions — accept the common variants.
    content = row.get("content") or row.get("transcript") or row.get("text") or ""
    if not content:
        return None
    return {"ticker": ticker.upper(),
            "quarter": row.get("quarter") or row.get("period"),
            "year": row.get("year"), "date": row.get("date"),
            "content": content, "source": "fmp"}


def _fetch_apininjas(ticker: str, quarter: Optional[int], year: Optional[int]) -> Optional[dict]:
    """API Ninjas earnings-transcript — genuine free tier (needs API_NINJAS_KEY).

    Endpoint requires an explicit quarter+year; when the caller wants "latest"
    we don't guess a quarter (would risk a miss), so this source only fires for
    a specific period. https://api-ninjas.com/api/earningstranscript
    """
    key = os.getenv("API_NINJAS_KEY", "").strip()
    if not key or not (quarter and year):
        return None
    url = (f"https://api.api-ninjas.com/v1/earningstranscript"
           f"?ticker={ticker.upper()}&year={year}&quarter={quarter}")
    try:
        req = urllib.request.Request(url, headers={"X-Api-Key": key,
                                                   "User-Agent": "financial-analyst/1.0",
                                                   "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as exc:
        logger.debug("api-ninjas transcript failed: %s", exc)
        return None
    if isinstance(data, list):
        data = data[0] if data else {}
    if not isinstance(data, dict):
        return None
    content = data.get("transcript") or data.get("content") or ""
    if not content:
        return None
    return {"ticker": ticker.upper(), "quarter": quarter, "year": year,
            "date": data.get("date"), "content": content, "source": "api-ninjas"}


def _fetch_local(ticker: str, quarter: Optional[int], year: Optional[int]) -> Optional[dict]:
    """Zero-key fallback: read a transcript file you've dropped on disk.

    Looks in $TRANSCRIPT_DIR (default ./transcripts) for, in order:
        {TICKER}_Q{q}_{year}.txt   (when a period is given)
        {TICKER}_latest.txt
        {TICKER}.txt
    Plain UTF-8 text — paste a transcript from anywhere (Motley Fool, the
    company IR site, Seeking Alpha) into one of these and this layer lights up
    with no account at all. Always available, so it's last in the chain.
    """
    base = os.getenv("TRANSCRIPT_DIR", os.path.join(os.path.dirname(__file__), "transcripts"))
    tk = ticker.upper()
    candidates = []
    if quarter and year:
        candidates.append(f"{tk}_Q{quarter}_{year}.txt")
    candidates += [f"{tk}_latest.txt", f"{tk}.txt"]
    for name in candidates:
        path = os.path.join(base, name)
        try:
            if os.path.isfile(path):
                with open(path, encoding="utf-8", errors="replace") as fh:
                    content = fh.read().strip()
                if content:
                    return {"ticker": tk, "quarter": quarter, "year": year,
                            "date": None, "content": content, "source": f"local:{name}"}
        except Exception as exc:
            logger.debug("local transcript read failed (%s): %s", path, exc)
    return None


# Ordered transcript sources (first that returns wins). Extend freely.
# Order = preference: paid/live API first, free API next, local file as the
# always-available zero-key fallback.
_SOURCES = [_fetch_fmp, _fetch_apininjas, _fetch_local]


def fetch_transcript(ticker: str, quarter: Optional[int] = None,
                     year: Optional[int] = None) -> Optional[dict]:
    """Fetch the latest (or a specific) earnings-call transcript. None if no source."""
    # cache the raw transcript (rarely changes once posted)
    try:
        import cache as _cache
        ckey = f"transcript_{quarter or 'latest'}_{year or ''}"
        cached = _cache.get(ticker.upper(), ckey)
        if cached is not None:
            return cached
    except Exception:
        _cache = None
    for src in _SOURCES:
        try:
            r = src(ticker, quarter, year)
        except Exception as exc:
            logger.debug("transcript source %s failed: %s", getattr(src, "__name__", src), exc)
            r = None
        if r:
            if _cache is not None:
                try:
                    _cache.set(ticker.upper(), ckey, r)
                except Exception:
                    pass
            return r
    return None


def _split_prepared_vs_qa(content: str) -> tuple[str, str]:
    """Best-effort split of prepared remarks vs Q&A (tone differs sharply between them)."""
    low = content.lower()
    markers = ["question-and-answer", "question and answer", "q&a session",
               "we will now begin the question", "first question", "the floor is now open"]
    idx = -1
    for m in markers:
        i = low.find(m)
        if i != -1:
            idx = i
            break
    if idx == -1:
        return content, ""
    return content[:idx], content[idx:]


def analyze(ticker: str, quarter: Optional[int] = None, year: Optional[int] = None,
            use_ai: bool = True) -> dict[str, Any]:
    """Score the earnings call: LM tone (prepared vs Q&A) + optional LLM synthesis.

    Never raises. Returns an 'error' note when no transcript source is configured
    (so the intelligence note can record the layer as unavailable, not crash).
    """
    tr = fetch_transcript(ticker, quarter, year)
    if not tr:
        return {"ticker": ticker.upper(), "error": "no_transcript",
                "note": ("No transcript available. FMP's full earnings-call transcript "
                         "endpoint is PAID (a free-tier key returns 402 Restricted); a "
                         "valid FMP_API_KEY only unlocks it on a paid plan. To enable this "
                         "layer for free, add a source to transcript_nlp._SOURCES "
                         "(e.g. API Ninjas earnings-transcript, or a local transcript file).")}

    content = tr["content"]
    prepared, qa = _split_prepared_vs_qa(content)

    # Reuse the Loughran-McDonald scorer from forensic_nlp for consistency.
    try:
        from forensic_nlp import score_lm
        lm_all = _lm_dict(score_lm(content))
        lm_prepared = _lm_dict(score_lm(prepared)) if prepared else None
        lm_qa = _lm_dict(score_lm(qa)) if qa else None
    except Exception as exc:
        logger.debug("LM scoring failed: %s", exc)
        lm_all = lm_prepared = lm_qa = None

    # Tone-shift read: management often more hedged/uncertain in unscripted Q&A.
    tone_shift = None
    if lm_prepared and lm_qa:
        tone_shift = {
            "uncertainty_delta_qa": round(lm_qa["uncertainty_ratio"] - lm_prepared["uncertainty_ratio"], 4),
            "hedging_delta_qa": round(lm_qa["hedging_ratio"] - lm_prepared["hedging_ratio"], 4),
            "sentiment_delta_qa": round(lm_qa["sentiment_net"] - lm_prepared["sentiment_net"], 4),
        }

    out = {
        "ticker": ticker.upper(),
        "period": f"Q{tr.get('quarter')} {tr.get('year')}".strip(),
        "date": tr.get("date"),
        "source": tr.get("source"),
        "word_count": len(content.split()),
        "has_qa_section": bool(qa),
        "lm_scores": lm_all,
        "lm_prepared": lm_prepared,
        "lm_qa": lm_qa,
        "tone_shift": tone_shift,
    }

    narrative = (_ai_synthesis(ticker, prepared, qa, out) if use_ai else None)
    if narrative:
        out["ai_analysis"] = narrative["text"]
        out["engine"] = narrative["engine"]
    else:
        out["engine"] = "lm-scores-only"
        out["signal"] = _rule_signal(lm_all, tone_shift)
    return out


def _lm_dict(lm) -> dict[str, Any]:
    return {"uncertainty_ratio": lm.uncertainty_ratio, "litigious_ratio": lm.litigious_ratio,
            "negative_ratio": lm.negative_ratio, "positive_ratio": lm.positive_ratio,
            "hedging_ratio": lm.hedging_ratio, "sentiment_net": lm.sentiment_net,
            "total_words": lm.total_words,
            "deception_phrases": lm.deception_phrases_found[:5]}


def _rule_signal(lm: Optional[dict], tone_shift: Optional[dict]) -> str:
    """Deterministic tone read when no LLM is available."""
    if not lm:
        return "insufficient data"
    flags = []
    if lm["uncertainty_ratio"] > 0.035:
        flags.append("elevated uncertainty language")
    if lm["hedging_ratio"] > 0.02:
        flags.append("heavy hedging")
    if tone_shift and tone_shift.get("uncertainty_delta_qa", 0) > 0.01:
        flags.append("management more uncertain in Q&A than prepared remarks")
    if lm["sentiment_net"] < -0.01:
        flags.append("net-negative tone")
    if not flags:
        return "Tone: confident/specific — no elevated deception markers"
    return "Tone caution: " + "; ".join(flags)


def _ai_synthesis(ticker: str, prepared: str, qa: str, scored: dict) -> Optional[dict]:
    """LLM synthesis of tone/guidance/Q&A, via the engine-agnostic seam. None if unconfigured."""
    try:
        import llm_provider
    except Exception:
        return None
    if not llm_provider.active_provider():
        return None
    system = ("You are a senior equity analyst who listens to earnings calls for tone, "
              "guidance quality, and evasiveness. You compare prepared remarks to Q&A, "
              "flag where management is vague or defensive, and never invent quotes.")
    prompt = f"""Analyze {ticker}'s earnings-call transcript for {scored.get('period','')}.

QUANTITATIVE TONE (Loughran-McDonald):
{json.dumps({k: scored.get(k) for k in ('lm_prepared','lm_qa','tone_shift')}, indent=2, default=str)[:1500]}

PREPARED REMARKS (excerpt):
{prepared[:3500]}

Q&A (excerpt):
{qa[:3000]}

Write a tight read (under 350 words):
1. TONE — confident/specific vs vague/defensive; did tone shift from prepared remarks to Q&A?
2. GUIDANCE QUALITY — is forward guidance specific and quantified, or hedged and evasive?
3. Q&A RED FLAGS — any questions management dodged, deflected, or answered non-specifically?
4. NET READ — does the call CONFIRM or UNDERCUT the reported numbers? One-line takeaway.
Ground every claim in the transcript; do not fabricate quotes or numbers."""
    text = llm_provider.complete(prompt, system=system, max_tokens=900, temperature=0.3)
    if not text:
        return None
    return {"text": text, "engine": llm_provider.describe()}


if __name__ == "__main__":
    import sys
    try:
        from dotenv import load_dotenv
        load_dotenv(override=True)
    except Exception:
        pass
    t = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    print(json.dumps(analyze(t, use_ai="--no-ai" not in sys.argv), indent=2, default=str))
