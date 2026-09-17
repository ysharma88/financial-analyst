"""Market Reading Aggregator.

Pulls the curated reading stack (free RSS today; sanctioned member/API feeds
when a token is configured) into one holdings-filtered digest. Wires into the
Phase-2 weekend routine so Sat/Sun prep carries fresh, relevant headlines.

Design & guardrails:
  * FREE feeds are public RSS — meant for programmatic consumption, no auth.
  * SUBSCRIPTION feeds are ONLY the sanctioned kind: a publisher-issued member
    RSS URL (e.g. Stratechery's tokenized feed) or licensed API, supplied via
    .env. We NEVER scrape paywalled full-text with login credentials — that
    violates publisher ToS. Missing token => the source is simply skipped.
  * Fetch is best-effort and time-boxed; any feed that errors is skipped, never
    fatal. Fully offline => empty digest, no crash.

API (JSON-friendly dicts for MCP):
    get_market_reading(tickers=None, per_feed=4, include=None) -> digest
    list_sources() -> configured feeds + which subscription slots are unset
"""
from __future__ import annotations

import os
import re
from typing import Any, Optional

# ── free feeds (public RSS) ────────────────────────────────────────────────────
FREE_FEEDS: list[dict[str, str]] = [
    {"key": "reuters_markets", "name": "Reuters Markets", "tier": "free",
     "url": "https://www.reutersagency.com/feed/?best-topics=business-finance&post_type=best"},
    {"key": "google_news_markets", "name": "Google News — Markets", "tier": "free",
     "url": "https://news.google.com/rss/search?q=stock+market+OR+semiconductor+OR+Federal+Reserve+when:2d&hl=en-US&gl=US&ceid=US:en"},
    {"key": "yahoo_finance", "name": "Yahoo Finance", "tier": "free",
     "url": "https://finance.yahoo.com/news/rssindex"},
    {"key": "marketwatch_top", "name": "MarketWatch Top Stories", "tier": "free",
     "url": "https://feeds.content.dowjones.io/public/rss/mw_topstories"},
    {"key": "marketwatch_markets", "name": "MarketWatch Markets", "tier": "free",
     "url": "https://feeds.content.dowjones.io/public/rss/mw_marketpulse"},
    {"key": "cnbc_finance", "name": "CNBC Finance", "tier": "free",
     "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664"},
    {"key": "ft_unhedged", "name": "FT Alphaville / Unhedged", "tier": "free",
     "url": "https://www.ft.com/alphaville?format=rss"},
    {"key": "semianalysis", "name": "SemiAnalysis", "tier": "free",
     "url": "https://www.semianalysis.com/feed"},
    {"key": "stratechery_free", "name": "Stratechery (free posts)", "tier": "free",
     "url": "https://stratechery.com/feed/"},
    {"key": "fed_press", "name": "Federal Reserve Press", "tier": "free",
     "url": "https://www.federalreserve.gov/feeds/press_all.xml"},
    {"key": "economist_finance", "name": "The Economist Finance", "tier": "free",
     "url": "https://www.economist.com/finance-and-economics/rss.xml"},
]

# ── subscription feeds — SANCTIONED member/API feeds only, via .env token ───────
# Each reads a URL from an env var; if unset, the source is skipped (not scraped).
SUBSCRIPTION_FEEDS: list[dict[str, str]] = [
    {"key": "stratechery_member", "name": "Stratechery (member)", "tier": "subscription",
     "env": "STRATECHERY_MEMBER_RSS",
     "hint": "Paid members: Account page -> personal RSS URL (contains your token)."},
    {"key": "ft_api", "name": "Financial Times (licensed)", "tier": "subscription",
     "env": "FT_RSS_URL",
     "hint": "FT licensed/edu RSS or headlines API URL."},
    {"key": "wsj_member", "name": "WSJ / Dow Jones", "tier": "subscription",
     "env": "WSJ_RSS_URL",
     "hint": "WSJ member or Dow Jones bundle feed URL if your plan provides one."},
    {"key": "bloomberg_api", "name": "Bloomberg", "tier": "subscription",
     "env": "BLOOMBERG_FEED_URL",
     "hint": "Bloomberg authenticated feed/API endpoint."},
    {"key": "barrons_member", "name": "Barron's", "tier": "subscription",
     "env": "BARRONS_RSS_URL",
     "hint": "Barron's (Dow Jones) member feed URL."},
]

# holdings → keywords, so a headline about a company matches even without the ticker.
_TICKER_ALIASES: dict[str, list[str]] = {
    "TSM": ["tsmc", "taiwan semiconductor"], "SKHY": ["sk hynix", "hynix", "hbm", "memory chip"],
    "NVDA": ["nvidia"], "AAPL": ["apple"], "MSFT": ["microsoft"], "GOOGL": ["google", "alphabet"],
    "AMZN": ["amazon"], "META": ["meta", "facebook"], "AMD": ["amd", "advanced micro"],
    "INTC": ["intel"], "BABA": ["alibaba"], "NKE": ["nike"], "TSLA": ["tesla"],
    "IBKR": ["interactive brokers"], "TEAM": ["atlassian"], "NFLX": ["netflix"],
    "UBER": ["uber"], "ONON": [" on holding", " on running"],
}
# macro keywords always worth surfacing
_MACRO_KEYWORDS = ["fed", "fomc", "cpi", "inflation", "rate", "yield", "treasury",
                   "jobs", "payroll", "oil", "crude", "semiconductor", "chip", "ai capex"]


def _keywords_for(tickers: list[str]) -> list[str]:
    kw = list(_MACRO_KEYWORDS)
    for t in tickers:
        kw.append(t.lower())
        kw.extend(_TICKER_ALIASES.get(t.upper(), []))
    return kw


def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text or "")           # strip HTML
    return re.sub(r"\s+", " ", text).strip()


def _relevance(title: str, summary: str, keywords: list[str]) -> list[str]:
    blob = f"{title} {summary}".lower()
    return sorted({kw for kw in keywords if kw in blob})


def _fetch_feed(url: str, per_feed: int) -> list[dict[str, Any]]:
    """Best-effort parse of one feed; returns [] on any failure."""
    try:
        import feedparser
        parsed = feedparser.parse(url, request_headers={"User-Agent": "Mozilla/5.0 (portfolio-reader)"})
        items = []
        for e in parsed.entries[: max(per_feed * 3, per_feed)]:  # over-fetch, filter later
            items.append({
                "title": _clean(getattr(e, "title", "")),
                "summary": _clean(getattr(e, "summary", ""))[:400],
                "link": getattr(e, "link", ""),
                "published": getattr(e, "published", getattr(e, "updated", "")),
            })
        return items
    except Exception:
        return []


def _active_feeds(include: Optional[list[str]]) -> list[dict[str, str]]:
    feeds = list(FREE_FEEDS)
    for sf in SUBSCRIPTION_FEEDS:
        url = os.getenv(sf["env"], "").strip()
        if url:                                          # only if a token/URL is configured
            feeds.append({**sf, "url": url})
    if include:
        want = set(include)
        feeds = [f for f in feeds if f["key"] in want]
    return feeds


def get_market_reading(tickers: Optional[list[str]] = None, per_feed: int = 4,
                       include: Optional[list[str]] = None) -> dict[str, Any]:
    """Aggregate the reading stack into a holdings-filtered digest.

    tickers: holdings to prioritize (defaults to the regime universe).
    per_feed: max relevant items kept per source.
    include: optional list of feed keys to restrict to.
    """
    if tickers is None:
        try:
            import regime_module as _r
            tickers = list(_r.load_regime()["triggers"].keys())
        except Exception:
            tickers = []
    keywords = _keywords_for(tickers or [])

    feeds = _active_feeds(include)
    sources_out, all_relevant, skipped = [], [], []

    for f in feeds:
        items = _fetch_feed(f["url"], per_feed)
        if not items:
            skipped.append(f["name"])
            continue
        scored = []
        for it in items:
            hits = _relevance(it["title"], it["summary"], keywords)
            it["matches"] = hits
            scored.append(it)
        # relevant first (most keyword hits), then keep top N
        scored.sort(key=lambda x: len(x["matches"]), reverse=True)
        relevant = [x for x in scored if x["matches"]][:per_feed]
        top = relevant if relevant else scored[:2]      # always show a little, even if no match
        for it in top:
            it["source"] = f["name"]; it["tier"] = f["tier"]
        sources_out.append({"source": f["name"], "tier": f["tier"], "kept": len(top), "items": top})
        all_relevant.extend([it for it in top if it["matches"]])

    all_relevant.sort(key=lambda x: len(x["matches"]), reverse=True)
    return {
        "tickers": tickers,
        "feeds_ok": len(sources_out),
        "feeds_skipped": skipped,
        "top_relevant": all_relevant[:12],
        "by_source": sources_out,
        "note": ("Free RSS + any sanctioned member feeds configured in .env. "
                 "Paywalled full-text is never scraped."),
    }


def list_sources() -> dict[str, Any]:
    """Show configured feeds and which subscription slots are unset."""
    subs = []
    for sf in SUBSCRIPTION_FEEDS:
        configured = bool(os.getenv(sf["env"], "").strip())
        subs.append({"name": sf["name"], "env": sf["env"],
                     "configured": configured, "hint": sf["hint"]})
    return {
        "free": [{"key": f["key"], "name": f["name"]} for f in FREE_FEEDS],
        "subscription": subs,
        "how_to_add_subscription": (
            "Add the publisher's sanctioned member-RSS URL or licensed API URL to .env "
            "under the listed env var (e.g. STRATECHERY_MEMBER_RSS=https://...). "
            "Never a scraped-paywall workaround."),
    }


if __name__ == "__main__":
    import json, sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else "read"
    if cmd == "sources":
        print(json.dumps(list_sources(), indent=2))
    else:
        print(json.dumps(get_market_reading(per_feed=3), indent=2))
