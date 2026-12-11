"""News & sentiment analysis — fetches headlines and scores sentiment.

Uses the Claude API (claude-sonnet-4-6) when ANTHROPIC_API_KEY is set, scoring
all headlines in a single batched call. Falls back to the original keyword-based
engine when the key is absent or the API call fails.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

import yfinance as yf

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Keyword-based fallback lexicon (finance-specific)
# ---------------------------------------------------------------------------
BULLISH_WORDS = {
    "beat", "beats", "surge", "surges", "soar", "soars", "rally", "rallies",
    "upgrade", "upgrades", "upgraded", "outperform", "buy", "bullish",
    "record", "high", "growth", "grows", "profit", "profitable", "strong",
    "boost", "boosts", "boosted", "gain", "gains", "positive", "optimistic",
    "breakout", "momentum", "recovery", "recovers", "innovation", "expand",
    "expansion", "dividend", "buyback", "repurchase", "approval", "approved",
    "partnership", "deal", "acquisition", "acquires", "launch", "launches",
    "exceed", "exceeds", "exceeded", "expectations", "upside", "raise",
    "raises", "raised", "accelerate", "accelerates", "robust", "resilient",
    "opportunity", "opportunities", "revenue", "earnings", "beat",
    "overweight", "top pick", "best", "winner", "winning",
}

BEARISH_WORDS = {
    "miss", "misses", "fall", "falls", "decline", "declines", "drop", "drops",
    "downgrade", "downgrades", "downgraded", "underperform", "sell", "bearish",
    "low", "loss", "losses", "weak", "weakness", "risk", "risks", "risky",
    "crash", "crashes", "plunge", "plunges", "warning", "warns", "concern",
    "concerns", "recession", "slowdown", "layoff", "layoffs", "cut", "cuts",
    "lawsuit", "sued", "fine", "fined", "penalty", "investigation", "probe",
    "fraud", "scandal", "bankruptcy", "debt", "default", "tariff", "tariffs",
    "sanctions", "ban", "banned", "restriction", "restrictions", "delay",
    "delayed", "shortage", "shortages", "recall", "inflation", "overvalued",
    "bubble", "underweight", "worst", "loser", "losing", "negative",
    "disappointing", "disappointed", "below", "miss", "missed",
}

REGULATORY_WORDS = {
    "regulation", "regulatory", "sec", "fda", "ftc", "antitrust", "compliance",
    "legislation", "bill", "law", "policy", "mandate", "ruling", "court",
    "hearing", "subpoena", "audit", "oversight", "enforcement", "approval",
    "clearance", "patent", "license", "permit",
}


# Company-name aliases for the subject-relevance check. The premarket path calls
# analyze(ticker) with no company_name, and a symbol like "INTC" never appears in
# prose headlines ("Intel ..."), so we need the name token to detect relevance.
# Only needs the distinctive token(s), not the full legal name.
TICKER_ALIASES = {
    "INTC": ["intel"], "GOOGL": ["google", "alphabet"], "GOOG": ["google", "alphabet"],
    "AMZN": ["amazon"], "MSFT": ["microsoft"], "AAPL": ["apple"], "META": ["meta", "facebook"],
    "TSLA": ["tesla"], "NVDA": ["nvidia"], "AMD": ["amd"], "TSM": ["tsmc", "taiwan semi"],
    "SKHY": ["sk hynix", "hynix"], "BABA": ["alibaba"], "NKE": ["nike"], "IBKR": ["interactive brokers"],
    "TEAM": ["atlassian"], "NFLX": ["netflix"], "UBER": ["uber"], "ONON": ["on holding", "on running"],
}

# Corporate-suffix noise stripped when deriving name tokens from company_name.
_CORP_SUFFIXES = {
    "corporation", "corp", "inc", "incorporated", "company", "co", "ltd", "limited",
    "plc", "holdings", "holding", "group", "the", "platforms", "technologies",
    "technology", "sa", "nv", "ag", "and",
}


@dataclass
class NewsItem:
    title: str
    summary: str
    publisher: str
    published_at: str
    url: str
    sentiment_score: float  # -1 to +1
    sentiment_label: str  # "Bullish", "Bearish", "Neutral"
    is_regulatory: bool
    key_topics: List[str] = field(default_factory=list)
    relevance: float = 1.0  # 0-1: how much the article is ABOUT this ticker vs a passing mention


@dataclass
class NewsSentimentResult:
    ticker: str
    company_name: str
    articles: List[NewsItem] = field(default_factory=list)
    overall_sentiment: float = 0.0  # -1 to +1
    sentiment_label: str = "Neutral"
    bullish_count: int = 0
    bearish_count: int = 0
    neutral_count: int = 0
    regulatory_count: int = 0
    summary: str = ""


# ---------------------------------------------------------------------------
# Claude-powered batch scorer
# ---------------------------------------------------------------------------

_LLM_SYSTEM = """\
You are a financial news sentiment analyst. Given a list of news headlines and \
summaries about a stock, score each one for sentiment from the perspective of \
a stock investor.

Return a JSON array (one object per article, same order as input) with exactly \
these fields:
  "score": float between -1.0 (very bearish) and +1.0 (very bullish)
  "label": one of "Bullish", "Slightly Bullish", "Neutral", "Slightly Bearish", "Bearish"
  "is_regulatory": true/false — does this article mention regulatory/legal matters?
  "topics": array of up to 4 strings from: \
["Earnings","Regulation","M&A","Product","Leadership","Market","Dividend","Analyst"]

Reply with only the JSON array and nothing else.\
"""


def _score_batch_with_llm(articles: list[dict]) -> Optional[list[dict]]:
    """Score all headlines in one LLM call via the vendor-neutral provider seam.

    Routes through llm_provider.complete() so the engine is a config choice
    (ANTHROPIC_API_KEY, or OPENAI_API_KEY + OPENAI_BASE_URL for OpenRouter/Groq/
    Ollama/etc.) rather than a hardcoded SDK. Returns per-article dicts, or None
    when no provider is configured or the call/parse fails — caller then falls
    back to the keyword engine.
    """
    try:
        import llm_provider
    except Exception:
        return None
    if not llm_provider.active_provider():
        return None

    lines = []
    for i, a in enumerate(articles, 1):
        lines.append(f"{i}. Title: {a['title']}\n   Summary: {a['summary'][:200]}")
    user_content = "\n\n".join(lines)

    raw = llm_provider.complete(
        user_content,
        system=_LLM_SYSTEM,
        max_tokens=2048,
        temperature=0.0,
    )
    if not raw:
        return None
    try:
        raw = raw.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw)
        # Some models wrap the array in an object or add prose — extract the array.
        if not raw.startswith("["):
            m = re.search(r"\[.*\]", raw, re.DOTALL)
            if m:
                raw = m.group(0)
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else None
    except Exception as exc:
        logger.warning("LLM sentiment scoring parse failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------
class NewsSentimentAnalyzer:

    def analyze(self, ticker: str, company_name: str = "") -> NewsSentimentResult:
        result = NewsSentimentResult(ticker=ticker, company_name=company_name)

        try:
            stock = yf.Ticker(ticker)
            raw_news = stock.news
            if not raw_news:
                # yfinance's news endpoint intermittently returns [] (seen 2026-10-07
                # on yfinance 1.5.2) while Yahoo's per-ticker RSS still serves.
                raw_news = self._rss_fallback(ticker)
            if not raw_news:
                result.summary = "No recent news available."
                return result
        except Exception as e:
            logger.error("Failed to fetch news for %s: %s", ticker, e)
            result.summary = "Could not fetch news data."
            return result

        # Parse articles first (without scores)
        parsed: list[dict] = []
        for item in raw_news:
            content = item.get("content", {})
            title = content.get("title", "")
            summary_text = content.get("summary", "")
            pub_date = content.get("pubDate", "")
            provider = content.get("provider", {})
            publisher_name = provider.get("displayName", "") if isinstance(provider, dict) else str(provider)
            url = content.get("canonicalUrl", {})
            if isinstance(url, dict):
                url = url.get("url", "")
            if not title:
                continue
            parsed.append({
                "title": title,
                "summary": summary_text,
                "publisher": publisher_name,
                "published_at": self._format_date(pub_date),
                "url": str(url),
            })

        if not parsed:
            result.summary = "No analyzable news found."
            return result

        # Score via the LLM provider seam; fall back to keyword engine
        llm_scores = _score_batch_with_llm(parsed)

        name_tokens = self._name_tokens(ticker, company_name)

        for i, p in enumerate(parsed):
            if llm_scores and i < len(llm_scores):
                cs = llm_scores[i]
                score = float(cs.get("score", 0.0))
                score = max(-1.0, min(1.0, score))
                label = cs.get("label", "Neutral")
                is_reg = bool(cs.get("is_regulatory", False))
                topics = list(cs.get("topics", []))[:4]
            else:
                score, label = self._score_text_keyword(p["title"], p["summary"])
                is_reg = self._check_regulatory(p["title"], p["summary"])
                topics = self._extract_topics(p["title"], p["summary"])

            # Normalise label to 3-way for counting
            simple_label = (
                "Bullish" if "Bullish" in label and "Slightly" not in label
                else "Bearish" if "Bearish" in label and "Slightly" not in label
                else "Neutral" if label == "Neutral"
                else "Bullish" if label == "Slightly Bullish"
                else "Bearish"
            )

            relevance = self._relevance(p["title"], p["summary"], name_tokens)

            news_item = NewsItem(
                title=p["title"],
                summary=p["summary"][:300] if p["summary"] else "",
                publisher=p["publisher"],
                published_at=p["published_at"],
                url=p["url"],
                sentiment_score=round(score, 3),
                sentiment_label=label,
                is_regulatory=is_reg,
                key_topics=topics,
                relevance=round(relevance, 2),
            )
            result.articles.append(news_item)

            # Only count an article toward the bull/bear tally if it is genuinely
            # about the subject — passing mentions in sector roundups (low
            # relevance) are excluded so they can't inflate the headline count.
            if relevance >= 0.5:
                if simple_label == "Bullish":
                    result.bullish_count += 1
                elif simple_label == "Bearish":
                    result.bearish_count += 1
                else:
                    result.neutral_count += 1
                if is_reg:
                    result.regulatory_count += 1

        if result.articles:
            # Overall sentiment weights each article by recency AND subject
            # relevance, so a stock's own news dominates over sector-basket
            # headlines that merely name it. Falls back to recency-only weighting
            # if every article scored zero relevance (no name tokens available).
            scores = [a.sentiment_score for a in result.articles]
            rels = [a.relevance for a in result.articles]
            recency = list(range(len(scores), 0, -1))
            weights = [rec * rel for rec, rel in zip(recency, rels)]
            if sum(weights) <= 0:
                weights = recency
            result.overall_sentiment = round(
                sum(s * w for s, w in zip(scores, weights)) / sum(weights), 3
            )

            if result.overall_sentiment > 0.15:
                result.sentiment_label = "Bullish"
            elif result.overall_sentiment > 0.05:
                result.sentiment_label = "Slightly Bullish"
            elif result.overall_sentiment > -0.05:
                result.sentiment_label = "Neutral"
            elif result.overall_sentiment > -0.15:
                result.sentiment_label = "Slightly Bearish"
            else:
                result.sentiment_label = "Bearish"

            total = len(result.articles)
            relevant = result.bullish_count + result.bearish_count + result.neutral_count
            if llm_scores:
                try:
                    import llm_provider
                    engine = llm_provider.describe()
                except Exception:
                    engine = "AI"
            else:
                engine = "keyword"
            aside = f" ({total - relevant} sector mentions down-weighted)" if total > relevant else ""
            result.summary = (
                f"{relevant} of {total} articles on-subject ({engine}) — "
                f"{result.bullish_count} bullish, {result.bearish_count} bearish, "
                f"{result.neutral_count} neutral"
                f"{f', {result.regulatory_count} regulatory' if result.regulatory_count else ''}"
                f"{aside}"
            )
        else:
            result.summary = "No analyzable news found."

        return result

    # ------------------------------------------------------------------
    # Subject relevance — how much an article is ABOUT this ticker
    # ------------------------------------------------------------------

    def _name_tokens(self, ticker: str, company_name: str) -> list[str]:
        """Distinctive lowercase name tokens used to detect subject relevance."""
        toks: list[str] = []
        toks += TICKER_ALIASES.get(ticker.upper(), [])
        if company_name:
            for w in re.findall(r"[A-Za-z]+", company_name.lower()):
                if w not in _CORP_SUFFIXES and len(w) > 2:
                    toks.append(w)
        # de-dup, keep order
        return list(dict.fromkeys(toks))

    def _relevance(self, title: str, summary: str, name_tokens: list[str]) -> float:
        """0-1 score for how much a headline is ABOUT the subject vs a passing
        mention in a multi-name roundup.

        The defect this fixes: sector-list articles ("Applied Materials, AMD,
        Broadcom, Lam Research, and Marvell ... Skyrocket") that name the subject
        as item #4 were counted with full weight, inflating the aggregate toward
        the sector's mood instead of the stock's own news.
        """
        if not name_tokens:
            return 1.0  # can't assess — don't penalise
        t = title.lower()
        s = (summary or "").lower()
        in_title = any(tok in t for tok in name_tokens)
        in_summary = any(tok in s for tok in name_tokens)

        # Roundup detector: a title that lists many capitalised names / comma-
        # separated tickers is a basket story, not a single-name story.
        proper_runs = re.findall(r"\b[A-Z][a-zA-Z.&]+(?:\s+[A-Z][a-zA-Z.&]+)*", title)
        n_commas = title.count(",")
        looks_like_roundup = n_commas >= 2 or len(proper_runs) >= 4

        if not in_title and not in_summary:
            return 0.15                      # named nowhere we parsed — weak/tangential
        if in_title and not looks_like_roundup:
            return 1.0                       # headline is genuinely about the subject
        if in_title and looks_like_roundup:
            return 0.4                       # subject is one of several names in a list
        return 0.55                          # body-only mention, single-name context

    # ------------------------------------------------------------------
    # Keyword-based fallback (original logic)
    # ------------------------------------------------------------------

    def _score_text_keyword(self, title: str, summary: str) -> tuple:
        text = (title + " " + summary).lower()
        words = set(re.findall(r'\b\w+\b', text))

        bull_hits = words & BULLISH_WORDS
        bear_hits = words & BEARISH_WORDS

        bull_count = len(bull_hits)
        bear_count = len(bear_hits)

        title_words = set(re.findall(r'\b\w+\b', title.lower()))
        bull_count += len(title_words & BULLISH_WORDS)
        bear_count += len(title_words & BEARISH_WORDS)

        total = bull_count + bear_count
        if total == 0:
            return 0.0, "Neutral"

        # Laplace smoothing: divide by (hits + K) instead of hits, so a single
        # keyword no longer saturates the score to ±1.0. A lone "buy" now yields
        # 1/(1+2)=0.33, not 1.0 — the old formula rated almost every headline a
        # maximal bull/bear, which is why an entire feed read "Bullish".
        _K = 2.0
        score = (bull_count - bear_count) / (total + _K)

        # Context flippers the bag-of-words model gets wrong:
        #  - a question headline ("Should You Buy X?") is not an endorsement
        #  - "near/at 52-week low", "off highs" are bearish even amid bull words
        low_t = text
        if "?" in title:
            score *= 0.4
        if re.search(r"52[- ]?week low|record low|multi[- ]?year low|near .*low", low_t):
            score = min(score, -0.2)

        score = max(-1.0, min(1.0, score))

        if score > 0.15:
            label = "Bullish"
        elif score < -0.15:
            label = "Bearish"
        else:
            label = "Neutral"

        return round(score, 3), label

    def _check_regulatory(self, title: str, summary: str) -> bool:
        text = (title + " " + summary).lower()
        words = set(re.findall(r'\b\w+\b', text))
        return len(words & REGULATORY_WORDS) > 0

    def _extract_topics(self, title: str, summary: str) -> List[str]:
        text = (title + " " + summary).lower()
        topics = []

        topic_keywords = {
            "Earnings": {"earnings", "revenue", "profit", "eps", "quarterly", "annual"},
            "Regulation": REGULATORY_WORDS,
            "M&A": {"acquisition", "merger", "deal", "buyout", "takeover", "acquires"},
            "Product": {"launch", "product", "release", "innovation", "patent", "technology"},
            "Leadership": {"ceo", "cfo", "executive", "management", "board", "appoint"},
            "Market": {"market", "stock", "shares", "trading", "rally", "crash", "volatility"},
            "Dividend": {"dividend", "buyback", "repurchase", "payout"},
            "Analyst": {"analyst", "upgrade", "downgrade", "target", "rating", "forecast"},
        }

        words = set(re.findall(r'\b\w+\b', text))
        for topic, keywords in topic_keywords.items():
            if words & keywords:
                topics.append(topic)

        return topics[:4]

    @staticmethod
    def _rss_fallback(ticker: str, limit: int = 15) -> list[dict]:
        """Yahoo per-ticker RSS, reshaped to yfinance's {"content": {...}} items so
        the parsing/scoring path below is unchanged. Returns [] on any failure."""
        try:
            import feedparser
            feed = feedparser.parse(
                f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US",
                request_headers={"User-Agent": "Mozilla/5.0"})
        except Exception as exc:
            logger.warning("RSS news fallback failed for %s: %s", ticker, exc)
            return []
        items = []
        for e in feed.entries[:limit]:
            pub = ""
            if getattr(e, "published_parsed", None):
                pub = datetime(*e.published_parsed[:6]).isoformat() + "Z"
            items.append({"content": {
                "title": re.sub(r"<[^>]+>", "", getattr(e, "title", "")).strip(),
                "summary": re.sub(r"<[^>]+>", "", getattr(e, "summary", "")).strip()[:500],
                "pubDate": pub,
                "provider": {"displayName": "Yahoo Finance RSS"},
                "canonicalUrl": {"url": getattr(e, "link", "")},
            }})
        return items

    def _format_date(self, date_str: str) -> str:
        if not date_str:
            return ""
        try:
            dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            return dt.strftime("%b %d, %Y %H:%M")
        except Exception:
            return date_str[:16]
