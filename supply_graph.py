"""Supply-chain read-through graph — the 'SPLC' seam.

WHAT THIS IS
------------
Bloomberg's supply-chain function (SPLC) is one of the last real BI capabilities
this app didn't cover: it maps a company's suppliers and customers and lets you
reason about *read-through* — "NVDA guided demand down; what does that imply for
its suppliers (TSM, Micron) and its customers (the hyperscalers)?" That
cross-company inference is where a lot of an analyst's edge lives, because a
signal on one name is usually a signal on its whole value chain.

HONEST SCOPING
--------------
There is no free, authoritative supply-chain dataset (SPLC is a licensed product
built from filings + expert curation). So this graph is **curated, not
exhaustive**: a hand-maintained seed of the major relationships most likely to
sit in a personal US-equity book (mega-cap tech, semis, the AI capex chain),
each edge tagged with what flows and how material it is. It is transparent about
coverage — a ticker with no edges returns an explicit "not in graph" rather than
a false-empty. Extend ``EDGES`` / ``COMPETITORS`` freely as your book grows.

The value is the **reasoning layer**, not the data volume: given a signal on one
name (direction + what's driving it), it walks one hop up (suppliers), one hop
down (customers) and sideways (competitors), applies a demand/supply/pricing
read-through matrix, and flags which touched names are in *your* book.

API:
    neighbors(ticker) -> dict                      # raw graph query
    read_through(ticker, direction="negative", driver="demand",
                 portfolio=None, use_ai=True) -> dict
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ── the graph: directed supplier -> customer edges ────────────────────────────
# Each edge: supplier sells `what` to customer; `materiality` is a rough read on
# how important that link is to the *supplier's* revenue (high/med/low). Suppliers
# of X = edges where customer == X; customers of X = edges where supplier == X.
# Seed focus: the AI-capex / semiconductor / mega-cap chain. Extend freely.
EDGES: list[dict[str, str]] = [
    # ── foundry / fab-equipment layer (upstream of everything) ──
    {"supplier": "ASML", "customer": "TSM",   "what": "EUV lithography systems", "materiality": "high"},
    {"supplier": "ASML", "customer": "INTC",  "what": "EUV lithography systems", "materiality": "med"},
    {"supplier": "ASML", "customer": "SSNLF", "what": "EUV lithography systems", "materiality": "high"},
    {"supplier": "AMAT", "customer": "TSM",   "what": "deposition/etch tools",   "materiality": "high"},
    {"supplier": "LRCX", "customer": "TSM",   "what": "etch/deposition tools",   "materiality": "high"},
    {"supplier": "KLAC", "customer": "TSM",   "what": "process-control/inspection", "materiality": "high"},
    # ── foundry -> fabless chip designers ──
    {"supplier": "TSM",  "customer": "NVDA",  "what": "leading-edge wafer fab (3/4/5nm)", "materiality": "high"},
    {"supplier": "TSM",  "customer": "AMD",   "what": "leading-edge wafer fab", "materiality": "high"},
    {"supplier": "TSM",  "customer": "AAPL",  "what": "A/M-series SoC fab",     "materiality": "high"},
    {"supplier": "TSM",  "customer": "AVGO",  "what": "custom-silicon fab",     "materiality": "med"},
    {"supplier": "TSM",  "customer": "QCOM",  "what": "mobile SoC fab",         "materiality": "med"},
    {"supplier": "ARM",  "customer": "NVDA",  "what": "CPU core IP/architecture licenses", "materiality": "med"},
    {"supplier": "ARM",  "customer": "AAPL",  "what": "architecture license",   "materiality": "med"},
    {"supplier": "ARM",  "customer": "QCOM",  "what": "CPU core IP",            "materiality": "high"},
    # ── memory / components into the AI accelerator ──
    {"supplier": "MU",   "customer": "NVDA",  "what": "HBM3E high-bandwidth memory", "materiality": "high"},
    {"supplier": "SKHY", "customer": "NVDA",  "what": "HBM3E (lead HBM supplier)", "materiality": "high"},
    {"supplier": "AVGO", "customer": "GOOGL", "what": "custom TPU ASIC + networking", "materiality": "high"},
    {"supplier": "AVGO", "customer": "META",  "what": "custom ASIC + networking silicon", "materiality": "med"},
    # ── accelerator -> server ODM/OEM -> hyperscaler ──
    {"supplier": "NVDA", "customer": "SMCI",  "what": "GPUs for AI server assembly", "materiality": "high"},
    {"supplier": "NVDA", "customer": "DELL",  "what": "GPUs for AI server assembly", "materiality": "med"},
    {"supplier": "NVDA", "customer": "MSFT",  "what": "datacenter GPUs (Azure)",  "materiality": "high"},
    {"supplier": "NVDA", "customer": "META",  "what": "datacenter GPUs (training)", "materiality": "high"},
    {"supplier": "NVDA", "customer": "AMZN",  "what": "datacenter GPUs (AWS)",    "materiality": "high"},
    {"supplier": "NVDA", "customer": "GOOGL", "what": "datacenter GPUs (GCP)",    "materiality": "med"},
    {"supplier": "NVDA", "customer": "TSLA",  "what": "training-cluster GPUs",    "materiality": "med"},
    {"supplier": "AMD",  "customer": "MSFT",  "what": "MI-series accelerators + EPYC", "materiality": "med"},
    {"supplier": "AMD",  "customer": "META",  "what": "MI-series accelerators",   "materiality": "med"},
    {"supplier": "ANET", "customer": "META",  "what": "datacenter switching/networking", "materiality": "high"},
    {"supplier": "ANET", "customer": "MSFT",  "what": "datacenter switching",     "materiality": "med"},
    {"supplier": "VRT",  "customer": "MSFT",  "what": "datacenter power/thermal (liquid cooling)", "materiality": "med"},
    {"supplier": "VRT",  "customer": "AMZN",  "what": "datacenter power/thermal", "materiality": "med"},
    # ── Apple's own supply chain (consumer read-through) ──
    {"supplier": "AAPL", "customer": "AAPL",  "what": "(anchor)", "materiality": "low"},  # keeps AAPL a known node
    {"supplier": "QCOM", "customer": "AAPL",  "what": "modems (declining as Apple in-sources)", "materiality": "med"},
    # ── cloud/platform infra into consumer-app holdings (book read-through) ──
    {"supplier": "AMZN", "customer": "NFLX",  "what": "AWS cloud infra (streaming backbone)", "materiality": "low"},
    {"supplier": "GOOGL","customer": "UBER",  "what": "Google Cloud + Maps platform", "materiality": "low"},
]

# ── competitor / share-shift edges (undirected pairs) ─────────────────────────
COMPETITORS: list[dict[str, str]] = [
    {"a": "NVDA", "b": "AMD",   "arena": "AI accelerators / data-center GPU"},
    {"a": "NVDA", "b": "INTC",  "arena": "data-center compute (Gaudi)"},
    {"a": "AMD",  "b": "INTC",  "arena": "server + client CPU"},
    {"a": "TSM",  "b": "INTC",  "arena": "leading-edge foundry"},
    {"a": "TSM",  "b": "SSNLF", "arena": "leading-edge foundry"},
    {"a": "MU",   "b": "SKHY",  "arena": "HBM / DRAM"},
    {"a": "AVGO", "b": "MRVL",  "arena": "custom ASIC + networking silicon"},
    {"a": "ANET", "b": "CSCO",  "arena": "datacenter networking"},
    {"a": "MSFT", "b": "GOOGL", "arena": "hyperscale cloud + frontier AI"},
    {"a": "MSFT", "b": "AMZN",  "arena": "hyperscale cloud"},
    {"a": "AMZN", "b": "GOOGL", "arena": "hyperscale cloud"},
    # ── consumer / platform holdings (beyond the AI-capex chain) ──
    {"a": "NFLX", "b": "AMZN",  "arena": "streaming video (Prime Video)"},
    {"a": "NFLX", "b": "GOOGL", "arena": "streaming / ad-supported video (YouTube)"},
    {"a": "NFLX", "b": "AAPL",  "arena": "streaming (Apple TV+)"},
    {"a": "NKE",  "b": "ONON",  "arena": "athletic footwear & performance apparel"},
    {"a": "TEAM", "b": "MSFT",  "arena": "dev collaboration / productivity (Teams, GitHub, Loop)"},
    {"a": "TEAM", "b": "GOOGL", "arena": "team collaboration / workspace"},
    {"a": "BABA", "b": "AMZN",  "arena": "e-commerce + cloud (intl)"},
    {"a": "BABA", "b": "MSFT",  "arena": "cloud (Alibaba Cloud vs Azure, APAC)"},
    {"a": "UBER", "b": "TSLA",  "arena": "autonomous mobility / robotaxi (future)"},
]

# friendly names for the nodes we know (best-effort; unknowns fall back to ticker)
_NAMES = {
    "NVDA": "NVIDIA", "AMD": "AMD", "INTC": "Intel", "TSM": "TSMC", "ASML": "ASML",
    "AMAT": "Applied Materials", "LRCX": "Lam Research", "KLAC": "KLA", "MU": "Micron",
    "SKHY": "SK Hynix", "AVGO": "Broadcom", "MRVL": "Marvell", "ARM": "Arm",
    "QCOM": "Qualcomm", "AAPL": "Apple", "MSFT": "Microsoft", "META": "Meta",
    "GOOGL": "Alphabet", "AMZN": "Amazon", "TSLA": "Tesla", "SMCI": "Super Micro",
    "DELL": "Dell", "ANET": "Arista", "CSCO": "Cisco", "VRT": "Vertiv",
    "SSNLF": "Samsung Electronics",
    "NFLX": "Netflix", "NKE": "Nike", "ONON": "On Holding", "TEAM": "Atlassian",
    "BABA": "Alibaba", "UBER": "Uber",
}


def _name(t: str) -> str:
    return _NAMES.get(t.upper(), t.upper())


# ── graph queries ─────────────────────────────────────────────────────────────
def neighbors(ticker: str) -> dict[str, Any]:
    """Raw one-hop graph query: suppliers, customers, competitors of `ticker`."""
    t = ticker.upper()
    suppliers = [{"ticker": e["supplier"], "name": _name(e["supplier"]),
                  "what": e["what"], "materiality": e["materiality"]}
                 for e in EDGES if e["customer"] == t and e["supplier"] != t]
    customers = [{"ticker": e["customer"], "name": _name(e["customer"]),
                  "what": e["what"], "materiality": e["materiality"]}
                 for e in EDGES if e["supplier"] == t and e["customer"] != t]
    competitors = []
    for c in COMPETITORS:
        if c["a"] == t:
            competitors.append({"ticker": c["b"], "name": _name(c["b"]), "arena": c["arena"]})
        elif c["b"] == t:
            competitors.append({"ticker": c["a"], "name": _name(c["a"]), "arena": c["arena"]})
    return {
        "ticker": t, "name": _name(t),
        "in_graph": bool(suppliers or customers or competitors),
        "suppliers": suppliers, "customers": customers, "competitors": competitors,
    }


def _portfolio_tickers(explicit: Optional[list[str]]) -> set[str]:
    """Resolve the user's book: explicit arg > PORTFOLIO_TICKERS env > empty."""
    if explicit:
        return {t.upper().strip() for t in explicit if t and t.strip()}
    env = os.getenv("PORTFOLIO_TICKERS", "")
    if env.strip():
        return {t.upper().strip() for t in env.split(",") if t.strip()}
    return set()


# ── read-through reasoning matrix ─────────────────────────────────────────────
# Given a signal on the SUBJECT, what does it imply for each relationship class?
# Keyed by (relationship, direction, driver). Direction is the sign of the shock
# on the subject; driver is *why* it moved. Read-through sign is for the neighbor.
#   demand   — end-market volume (a beat = more units through the whole chain)
#   supply   — subject's own output constraint (a miss from scarcity)
#   pricing  — subject's ASP/margin move (subject captures more/less of the pie)
def _implication(rel: str, direction: str, driver: str) -> dict[str, str]:
    up = direction == "positive"
    # suppliers sit UPSTREAM of the subject: they sell INTO it → demand flows up.
    if rel == "supplier":
        if driver in ("demand", "supply"):
            sign = "positive" if up else "negative"
            why = ("subject demand read-through: more/less end-demand pulls more/less "
                   "of the supplier's components through the chain")
        elif driver == "pricing":
            sign = "neutral"
            why = ("subject pricing move is largely margin-mix at the subject; volume "
                   "to the supplier only moves if units move")
        else:
            sign, why = "neutral", "idiosyncratic to the subject; weak read-through upstream"
        return {"sign": sign, "why": why}
    # customers sit DOWNSTREAM: the subject is an INPUT/cost to them.
    if rel == "customer":
        if driver == "demand":
            sign = "positive" if up else "negative"
            why = ("shared end-market: strong/weak demand for the subject usually means "
                   "the same for its customers' AI/end products")
        elif driver == "pricing":
            sign = "negative" if up else "positive"
            why = ("input-cost read-through: subject raising/cutting price is a cost "
                   "headwind/tailwind for the customer's margins")
        elif driver == "supply":
            # Same sign as the subject: a scarcity miss (negative) starves the
            # customer of allocation; capacity relief (positive) lets it ship more.
            # (Was inverted, which contradicted the 'supply' definition above.)
            sign = "positive" if up else "negative"
            why = ("supply read-through: the subject's output gates the customer's ability "
                   "to ship — a constraint at the subject is a constraint for the customer")
        else:
            sign, why = "neutral", "idiosyncratic to the subject; weak read-through downstream"
        return {"sign": sign, "why": why}
    # competitors: share-shift vs rising-tide.
    if rel == "competitor":
        if driver == "pricing":
            sign = "negative" if up else "positive"
            why = "share/pricing war: subject strength typically comes at the competitor's expense"
        elif driver == "demand":
            sign = "positive" if up else "negative"
            why = "rising-tide: a demand-driven move usually lifts/sinks the whole arena"
        else:
            sign = "negative" if up else "positive"
            why = "share-shift: assume subject move is share taken from / lost to the competitor"
        return {"sign": sign, "why": why}
    return {"sign": "neutral", "why": ""}


_ARROW = {"positive": "▲", "negative": "▼", "neutral": "◦"}


def read_through(ticker: str, direction: str = "negative", driver: str = "demand",
                 portfolio: Optional[list[str]] = None, use_ai: bool = True) -> dict[str, Any]:
    """Propagate a signal on `ticker` across its value chain.

    direction: sign of the shock on the subject — "positive" | "negative".
    driver:    what's driving it — "demand" | "supply" | "pricing" | "idiosyncratic".
               This disambiguates read-through (a demand miss ≠ a pricing cut).
    portfolio: your book (tickers); overlaps are flagged. Falls back to
               PORTFOLIO_TICKERS env. Read-through into names you hold is the point.

    Never raises. Returns a structured graph + implications + a narrative.
    """
    direction = (direction or "negative").lower()
    if direction in ("neg", "bear", "bearish", "down", "miss"):
        direction = "negative"
    elif direction in ("pos", "bull", "bullish", "up", "beat"):
        direction = "positive"
    driver = (driver or "demand").lower()

    g = neighbors(ticker)
    book = _portfolio_tickers(portfolio)

    def _annotate(items: list[dict], rel: str) -> list[dict]:
        out = []
        for it in items:
            imp = _implication(rel, direction, driver)
            out.append({**it, "read_through": imp["sign"], "rationale": imp["why"],
                        "in_portfolio": it["ticker"] in book})
        return out

    suppliers = _annotate(g["suppliers"], "supplier")
    customers = _annotate(g["customers"], "customer")
    competitors = _annotate(g["competitors"], "competitor")

    touched = suppliers + customers + competitors
    held = [x for x in touched if x["in_portfolio"]]

    bundle = {
        "subject": {"ticker": g["ticker"], "name": g["name"]},
        "signal": {"direction": direction, "driver": driver},
        "in_graph": g["in_graph"],
        "suppliers": suppliers, "customers": customers, "competitors": competitors,
        "portfolio_hits": held,
        "portfolio_size": len(book),
        "coverage_note": ("Curated seed graph (not exhaustive SPLC). Absence of an edge "
                          "means 'not modeled', not 'no relationship'."),
    }
    if not g["in_graph"]:
        bundle["note"] = (f"{g['name']} ({g['ticker']}) is not in the curated supply graph yet. "
                          f"Add edges to supply_graph.EDGES/COMPETITORS to model it.")
        return bundle

    narrative = (_ai_narrative(bundle) if use_ai else None) or _template_narrative(bundle)
    bundle["narrative"] = narrative["text"]
    bundle["narrative_engine"] = narrative["engine"]
    return bundle


def _template_narrative(bundle: dict) -> dict:
    s = bundle["subject"]
    sig = bundle["signal"]
    lines = [f"READ-THROUGH — {s['name']} ({s['ticker']}) signal: {sig['direction'].upper()} "
             f"(driver: {sig['driver']})", ""]

    def _block(title, items):
        if not items:
            return
        lines.append(title)
        for it in items:
            hold = "  ⟵ IN YOUR BOOK" if it["in_portfolio"] else ""
            arena = it.get("what") or it.get("arena") or ""
            lines.append(f"  {_ARROW[it['read_through']]} {it['name']} ({it['ticker']}) "
                         f"[{it['read_through']}]{hold}")
            lines.append(f"      {arena} — {it['rationale']}")
        lines.append("")

    _block("SUPPLIERS (upstream — demand flows up):", bundle["suppliers"])
    _block("CUSTOMERS (downstream — subject is their input):", bundle["customers"])
    _block("COMPETITORS (share / rising-tide):", bundle["competitors"])

    if bundle["portfolio_hits"]:
        lines.append("PORTFOLIO IMPACT:")
        for h in bundle["portfolio_hits"]:
            lines.append(f"  {_ARROW[h['read_through']]} {h['name']} ({h['ticker']}) — {h['read_through']} read-through")
    else:
        lines.append("PORTFOLIO IMPACT: no modeled neighbor is in your book "
                      "(set PORTFOLIO_TICKERS or pass portfolio=[...]).")
    lines.append("")
    lines.append(bundle["coverage_note"])
    return {"text": "\n".join(lines), "engine": "deterministic-template"}


def _ai_narrative(bundle: dict) -> Optional[dict]:
    """Engine-agnostic narrative via the llm_provider seam. None if unconfigured."""
    import json
    try:
        import llm_provider
    except Exception:
        return None
    if not llm_provider.active_provider():
        return None
    system = ("You are a senior equity analyst writing a supply-chain read-through note. "
              "You reason about how a signal on one company propagates to its suppliers, "
              "customers, and competitors. Ground every claim in the graph edges given; "
              "never invent relationships not in the data.")
    prompt = f"""A signal has hit {bundle['subject']['name']} ({bundle['subject']['ticker']}):
direction={bundle['signal']['direction']}, driver={bundle['signal']['driver']}.

VALUE-CHAIN GRAPH + computed read-through signs (JSON):
{json.dumps({k: bundle[k] for k in ('suppliers', 'customers', 'competitors', 'portfolio_hits')}, indent=2)[:4000]}

Write a tight read-through note (under 350 words):
1. ONE-LINE TAKE — the signal and its dominant chain implication.
2. UPSTREAM — what it means for suppliers (and why).
3. DOWNSTREAM — what it means for customers (mind demand vs input-cost vs supply).
4. COMPETITIVE — share-shift vs rising-tide.
5. YOUR BOOK — call out by name every portfolio_hits name and the action-relevant read.
Respect the computed read_through signs; explain, don't contradict them."""
    text = llm_provider.complete(prompt, system=system, max_tokens=900, temperature=0.3)
    if not text:
        return None
    return {"text": text, "engine": llm_provider.describe()}


if __name__ == "__main__":
    import json
    import sys
    try:
        from dotenv import load_dotenv
        load_dotenv(override=True)
    except Exception:
        pass
    t = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    direction = sys.argv[2] if len(sys.argv) > 2 else "negative"
    drv = sys.argv[3] if len(sys.argv) > 3 else "demand"
    out = read_through(t, direction=direction, driver=drv, use_ai="--no-ai" not in sys.argv)
    print(json.dumps({k: v for k, v in out.items() if k != "narrative"}, indent=2))
    print("\n" + "=" * 70)
    print(out.get("narrative", out.get("note", "")))
