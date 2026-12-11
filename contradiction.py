"""Cross-signal contradiction detector — the 'signals disagree' meta-layer.

WHY THIS EXISTS (the differentiator)
------------------------------------
A Bloomberg terminal shows you 11 panels and makes YOU spot when they disagree.
The single most valuable thing a synthesis engine can do is spot it FOR you:
"the tape says BUY, but governance is CRITICAL and insiders dumped $417M with zero
buys — momentum is fighting the fundamentals." That contradiction-surfacing is the
edge no data feed gives you, because it requires holding every layer in one place
and reasoning about the SIGN of each.

This module is a pure meta-layer: it takes the already-computed layer signals from
intelligence_note._gather() and (a) reduces each to a directional STANCE
(bullish / bearish / neutral) with a strength and a one-line reason, then
(b) fires a curated set of named TENSIONS when strong signals point opposite ways.

It computes nothing new and hits no network — it only reasons over what resolved.
Never raises; a missing/failed layer is simply skipped (stance NA).

API:
    detect(layers: dict) -> dict
        {stances, contradictions, alignment, headline}
"""
from __future__ import annotations

from typing import Any, Optional

# ── stance model ───────────────────────────────────────────────────────────────
# Each extractor returns (score, reason) where score is a signed float roughly in
# [-1.5, +1.5]; sign = direction, magnitude = conviction. _label() buckets it.
_STRONG = 0.75
_MODERATE = 0.35

# Correlated-signal groups. Layers in the same group read the SAME underlying
# source, so they co-move and must not vote independently in the net sum:
# quality (Piotroski/Altman/Beneish), earnings_quality (accruals/FCF) and
# forensic_nlp (MD&A language) all derive from the same annual report — three
# lenses on one 10-K. Summing them linearly triple-counts one fact. We deflate
# each group's contribution by an EFFECTIVE-N factor at assumed intra-group
# correlation rho: n signals count as n / (1 + (n-1)*rho) independent votes.
# rho=0 -> no deflation; rho=1 -> the whole group counts as a single signal.
# Ungrouped layers (technical, sentiment, options, governance, ownership,
# transcript) are independent and pass through untouched.
_CORRELATION_GROUPS = {
    "financial_statements": {"quality", "earnings_quality", "forensic_nlp"},
}
_GROUP_RHO = 0.6  # 10-K-derived signals are strongly but not perfectly correlated


def _label(score: float) -> tuple[str, str]:
    """(stance, strength) from a signed score."""
    mag = abs(score)
    if mag < _MODERATE:
        return "NEUTRAL", "weak"
    strength = "strong" if mag >= _STRONG else "moderate"
    return ("BULLISH" if score > 0 else "BEARISH"), strength


def _stance(score: float, reasons: list[str]) -> dict[str, Any]:
    st, strg = _label(score)
    return {"stance": st, "strength": strg, "score": round(score, 3),
            "reason": "; ".join(r for r in reasons if r) or "no clear read"}


# ── per-layer stance extractors ─────────────────────────────────────────────────
def _quality(q: Optional[dict]) -> Optional[dict]:
    if not q:
        return None
    s = 0.0
    r: list[str] = []
    pf = q.get("piotroski_f")
    if pf is not None:
        if pf >= 7:
            s += 0.8; r.append(f"Piotroski {pf}/9 (strong)")
        elif pf <= 3:
            s -= 0.8; r.append(f"Piotroski {pf}/9 (weak)")
        else:
            r.append(f"Piotroski {pf}/9 (mixed)")
    z = q.get("altman_z")
    if z is not None:
        if z > 2.99:
            s += 0.6; r.append(f"Altman Z {z:.1f} (safe)")
        elif z < 1.81:
            s -= 0.8; r.append(f"Altman Z {z:.1f} (distress)")
        else:
            r.append(f"Altman Z {z:.1f} (grey zone)")
    if q.get("beneish_flag"):
        s -= 0.7; r.append("Beneish flags possible manipulation")
    return _stance(s, r)


def _earnings_quality(eq: Optional[dict]) -> Optional[dict]:
    if not eq:
        return None
    s = 0.0
    r: list[str] = []
    sig = str(eq.get("signal", "")).upper()
    if any(w in sig for w in ("GOOD", "ABOVE", "HIGH", "BULLISH")):
        s += 0.6; r.append(f"Earnings quality {eq.get('signal')}")
    elif any(w in sig for w in ("POOR", "BELOW", "LOW", "BEARISH")):
        s -= 0.6; r.append(f"Earnings quality {eq.get('signal')}")
    # Sloan: high accruals = low-quality earnings (bearish), regardless of headline.
    sloan = eq.get("sloan_accruals_ratio")
    if sloan is not None and sloan > 0.10:
        s -= 0.4; r.append(f"High Sloan accruals {sloan:.0%} (accrual-heavy profit)")
    flags = eq.get("quality_flags") or []
    if flags:
        r.append(f"{len(flags)} earnings-quality flag(s)")
    return _stance(s, r)


def _forensic(fn: Optional[dict]) -> Optional[dict]:
    if not fn or fn.get("error"):
        return None
    s = 0.0
    r: list[str] = []
    v = str(fn.get("verdict", "")).lower()
    if "clean" in v or "transparent" in v:
        s += 0.5; r.append(f"MD&A forensic verdict: {fn.get('verdict')}")
    elif any(w in v for w in ("aggressive", "evasive", "concern", "manipul", "red flag", "critical")):
        s -= 0.8; r.append(f"MD&A forensic verdict: {fn.get('verdict')}")
    elif "watch" in v:
        s -= 0.35; r.append(f"MD&A forensic verdict: {fn.get('verdict')}")
    lm = fn.get("lm") or {}
    dp = lm.get("deception_phrases") or []
    if dp:
        s -= 0.3; r.append(f"deception phrases: {', '.join(dp[:2])}")
    return _stance(s, r)


def _sentiment(snt: Optional[dict]) -> Optional[dict]:
    if not snt:
        return None
    ov = snt.get("overall_sentiment")
    if ov is None:
        return None
    s = max(-1.0, min(1.0, ov * 2))  # sentiment is typically small; scale up
    lbl = snt.get("sentiment_label", "")
    r = [f"News sentiment {lbl} ({snt.get('bullish',0)}↑/{snt.get('bearish',0)}↓)"]
    return _stance(s, r)


def _technical(t: Optional[dict], price: Optional[float] = None) -> Optional[dict]:
    if not t or t.get("error"):
        return None
    sc = t.get("overall_score")
    if sc is None:
        return None
    # technical overall_score is already ~[-1,1]; amplify slightly toward buckets
    s = max(-1.2, min(1.2, sc * 1.3))

    # Cross-check the discrete BUY/SELL label against the TAPE STRUCTURE before
    # trusting it. A composite 'BUY' can fire off longer-horizon signals (e.g.
    # price still above the 200-day) while the near-term tape is rolling over —
    # price below the 50-day with negative MACD. In that case the label
    # overstates conviction, so we TEMPER it toward neutral rather than floor it
    # up (the bug this fixes: AMD read BULLISH-moderate on a below-50-day,
    # MACD-negative tape). When structure CONFIRMS the label, we honor it by
    # flooring magnitude at 'moderate' so a genuine call isn't lost as NEUTRAL.
    ind = t.get("indicators") or {}
    macd = ind.get("MACD")
    sma50 = ind.get("SMA_50")
    sig = str(t.get("signal", "")).upper()

    weak, strong = [], []
    if macd is not None:
        (strong if macd > 0 else weak).append("MACD " + ("positive" if macd > 0 else "negative"))
    if price and sma50:
        (strong if price >= sma50 else weak).append(
            "price " + ("above" if price >= sma50 else "below") + " 50-day")

    note = ""
    if "BUY" in sig:
        if len(weak) >= 2:  # both momentum and trend-position against the label
            s = min(s, _MODERATE - 0.05)          # cap below 'moderate' bullish
            note = " — tape rolling (" + ", ".join(weak) + ")"
        elif s < _MODERATE and not weak:           # structure confirms → honor call
            s = _MODERATE
    elif "SELL" in sig:
        if len(strong) >= 2:
            s = max(s, -(_MODERATE - 0.05))
            note = " — tape firming (" + ", ".join(strong) + ")"
        elif s > -_MODERATE and not strong:
            s = -_MODERATE

    r = [f"Technical {t.get('signal','')} (score {sc:+.2f}){note}"]
    return _stance(s, r)


def _options(o: Optional[dict]) -> Optional[dict]:
    if not o or o.get("error"):
        return None
    s = 0.0
    r: list[str] = []
    pc = o.get("put_call_oi_ratio")
    if pc is not None:
        if pc > 1.15:
            s -= 0.5; r.append(f"Put/call OI {pc:.2f} (defensive positioning)")
        elif pc < 0.7:
            s += 0.5; r.append(f"Put/call OI {pc:.2f} (bullish-tilted)")
        else:
            r.append(f"Put/call OI {pc:.2f} (balanced)")
    return _stance(s, r)


def _governance(g: Optional[dict]) -> Optional[dict]:
    if not g:
        return None
    s = 0.0
    r: list[str] = []
    lvl = str(g.get("risk_level", "")).upper()
    if lvl in ("CRITICAL", "SEVERE"):
        s -= 1.0; r.append(f"Governance risk {lvl} ({g.get('risk_score')}/100)")
    elif lvl in ("HIGH", "ELEVATED"):
        s -= 0.7; r.append(f"Governance risk {lvl} ({g.get('risk_score')}/100)")
    elif lvl in ("LOW", "MINIMAL"):
        s += 0.3; r.append(f"Governance risk {lvl}")
    crit = [f for f in (g.get("red_flags") or [])
            if isinstance(f, dict) and f.get("severity") == "CRITICAL"]
    if crit:
        r.append(f"{len(crit)} CRITICAL flag(s): {crit[0].get('title')}")
    return _stance(s, r)


def _ownership(o: Optional[dict]) -> Optional[dict]:
    if not o:
        return None
    s = 0.0
    r: list[str] = []
    buys = o.get("open_market_buys") or 0
    sells = o.get("open_market_sells") or 0
    net = o.get("insider_net_usd") or 0
    if buys >= 2 and net > 0:
        s += 0.9; r.append(f"Insider cluster-buying (net ${net:,.0f})")
    elif buys == 0 and sells >= 3 and net < 0:
        s -= 0.7; r.append(f"Insider selling only, no buys (net ${net:,.0f})")
    elif net > 0:
        s += 0.3; r.append(f"Net insider buying (${net:,.0f})")
    elif net < 0:
        s -= 0.2; r.append(f"Net insider selling (${net:,.0f})")
    return _stance(s, r)


def _transcript(t: Optional[dict]) -> Optional[dict]:
    if not t or t.get("error"):
        return None
    s = 0.0
    r: list[str] = []
    sig = str(t.get("signal", "")).lower()
    if "caution" in sig:
        s -= 0.6; r.append(f"Call tone: {t.get('signal')}")
    elif "confident" in sig or "specific" in sig:
        s += 0.3; r.append("Call tone: confident/specific")
    ts = t.get("tone_shift") or {}
    d = ts.get("uncertainty_delta_qa")
    if d is not None and d > 0.01:
        s -= 0.3; r.append(f"more uncertain in Q&A than prepared (+{d:.1%})")
    return _stance(s, r)


# Order matters only for display. Label is the human name of the layer.
_EXTRACTORS = [
    ("quality", "Fundamental quality", _quality),
    ("earnings_quality", "Earnings quality", _earnings_quality),
    ("forensic_nlp", "MD&A forensics", _forensic),
    ("sentiment", "News sentiment", _sentiment),
    ("technical", "Technicals / tape", _technical),
    ("options", "Options positioning", _options),
    ("governance", "Governance", _governance),
    ("ownership", "Insider / ownership flow", _ownership),
    ("transcript", "Earnings-call tone", _transcript),
]


# ── named tensions — the curated, analyst-grade contradictions ───────────────────
def _sev(a: dict, b: dict) -> str:
    """Severity of a tension from the two opposing stances' strengths."""
    strong = sum(1 for x in (a, b) if x.get("strength") == "strong")
    return "HIGH" if strong == 2 else "MEDIUM" if strong == 1 else "LOW"


def _is(st: Optional[dict], direction: str, min_strength: str = "moderate") -> bool:
    if not st:
        return False
    if st["stance"] != direction:
        return False
    if min_strength == "strong":
        return st["strength"] == "strong"
    return st["strength"] in ("moderate", "strong")


def _named_tensions(S: dict[str, dict]) -> list[dict]:
    """Fire the curated tensions. S maps layer-key -> stance dict (present layers only)."""
    q, eq, fn = S.get("quality"), S.get("earnings_quality"), S.get("forensic_nlp")
    snt, tech, opt = S.get("sentiment"), S.get("technical"), S.get("options")
    gov, own, tr = S.get("governance"), S.get("ownership"), S.get("transcript")
    out: list[dict] = []

    def add(name, bull_st, bear_st, read):
        out.append({"tension": name, "severity": _sev(bull_st, bear_st),
                    "bullish_signal": bull_st["reason"], "bearish_signal": bear_st["reason"],
                    "read": read})

    # 1. Tape vs governance — momentum riding over a governance problem
    if _is(tech, "BULLISH") and _is(gov, "BEARISH"):
        add("Tape vs Governance", tech, gov,
            "Price momentum is bullish while governance risk is elevated — the tape is "
            "ignoring a structural risk that tends to matter only when it suddenly does.")
    # 2. Tape vs insiders — price up while insiders distribute
    if _is(tech, "BULLISH") and _is(own, "BEARISH"):
        add("Tape vs Insiders", tech, own,
            "The chart is bullish but insiders are net sellers with no open-market buys — "
            "the people with the most information are taking the other side of the rally.")
    # 3. Reported profit vs forensics — headline earnings vs their quality
    good_q = _is(q, "BULLISH") or _is(eq, "BULLISH")
    if good_q and _is(fn, "BEARISH"):
        add("Reported Profit vs Forensics", (q if _is(q, "BULLISH") else eq), fn,
            "Headline profitability looks healthy, but forensic language analysis flags the "
            "disclosure — reported profit may be lower-quality than the scorecard implies.")
    # 4. Reported numbers vs management tone — the words undercut the print
    if good_q and _is(tr, "BEARISH"):
        add("Numbers vs Management Tone", (q if _is(q, "BULLISH") else eq), tr,
            "The numbers are solid but the earnings-call tone is cautious/evasive — "
            "management's own words are less confident than the reported results.")
    # 5. Crowd vs fundamentals — news mood detached from the underlying
    if _is(snt, "BULLISH") and (_is(gov, "BEARISH") or _is(fn, "BEARISH")):
        add("Crowd vs Fundamentals", snt, (gov if _is(gov, "BEARISH") else fn),
            "News sentiment is upbeat while a fundamental/governance signal is negative — "
            "the crowd may be trading the story, not the risk.")
    if _is(snt, "BEARISH") and (_is(q, "BULLISH") or _is(eq, "BULLISH")):
        add("Crowd vs Fundamentals", (q if _is(q, "BULLISH") else eq), snt,
            "News flow is negative while the fundamental quality is strong — sentiment-driven "
            "weakness can be an entry point IF the quality signal holds.")
    # 6. Options positioning vs trend — market hedging into strength
    if _is(tech, "BULLISH") and _is(opt, "BEARISH"):
        add("Positioning vs Trend", tech, opt,
            "Price trend is bullish but options positioning is defensive (put-skew) — the "
            "options market is paying up to hedge a rally it doesn't fully trust.")
    # 7. Governance vs financial quality — clean books, dirty boardroom
    if _is(q, "BULLISH", "strong") and _is(gov, "BEARISH", "strong"):
        add("Financial Quality vs Governance", q, gov,
            "Financials are strong but governance is a serious red flag — the risk here is "
            "stewardship of good assets, not the assets themselves.")
    # 8. Forensics vs insiders corroboration (both bearish = NOT a contradiction, but a
    #    confirmed bear cluster worth calling out as high-conviction, handled in alignment)
    return out


def detect(layers: dict[str, Any], price: Optional[float] = None,
           horizon_days: int = 90) -> dict[str, Any]:
    """Reduce every resolved layer to a stance and surface where they disagree.

    ``price`` lets the technical extractor cross-check a discrete BUY/SELL label
    against tape structure (price vs 50-day). Optional and backward-compatible:
    when omitted it is read from the refdata layer.

    ``horizon_days`` selects which measured forward-return horizon the empirical
    layer weights are drawn from (see layer_weights). The net_score is a
    WEIGHTED sum of stance scores using those weights; with no resolved outcomes
    yet every weight is 1.0, so this is identical to the historical unweighted
    sum until real performance data exists.

    Returns:
      stances        — per-layer {stance, strength, score, reason}
      contradictions — curated named tensions (severity-ranked), highest first
      alignment      — {bull, bear, neutral counts, net_score, verdict, weighting}
      headline       — one-line lead: the top tension, or the confirmed direction
    """
    if price is None:  # fall back to the audited refdata price if present
        price = ((layers.get("refdata") or {}).get("values") or {}).get("price")

    stances: dict[str, dict] = {}
    for key, label, fn in _EXTRACTORS:
        st = fn(layers.get(key), price) if key == "technical" else fn(layers.get(key))
        if st is not None:
            st["layer"] = label
            stances[key] = st

    tensions = _named_tensions(stances)
    _rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    tensions.sort(key=lambda t: _rank.get(t["severity"], 3))

    bulls = [s for s in stances.values() if s["stance"] == "BULLISH"]
    bears = [s for s in stances.values() if s["stance"] == "BEARISH"]
    neut = [s for s in stances.values() if s["stance"] == "NEUTRAL"]

    # Weighted net lean. The empirical weights are derived from how well each
    # layer's score has actually predicted forward returns; cold-start is all
    # 1.0 (identical to the old unweighted sum). We annotate each stance with the
    # weight that was applied so the blend is fully auditable, but we do NOT
    # touch the stance's own 'score' (its direction/strength read is unchanged).
    weight_set = _load_weights(horizon_days)
    for key, st in stances.items():
        st["weight"] = round(weight_set.weight_for(key), 3)
    net = round(_grouped_net(stances, weight_set), 3)

    if tensions:
        verdict = f"CONFLICTED — {len(tensions)} signal tension(s), net lean {_dir(net)}"
    elif bulls and not bears:
        verdict = f"ALIGNED BULLISH — {len(bulls)} signals agree, none dissent"
    elif bears and not bulls:
        verdict = f"ALIGNED BEARISH — {len(bears)} signals agree, none dissent"
    else:
        # Both bull AND bear signals present, but not the SIMULTANEOUS strong-vs-strong
        # clash that fires a named tension. Lead with the net direction & its strength —
        # never call a decisively-leaning read "MIXED" (that reads as "no signal").
        mag = abs(net)
        if mag < _MODERATE:
            verdict = f"MIXED — signals offset, no decisive lean (net {net:+.2f})"
        else:
            strength = "strongly" if mag >= _STRONG else "moderately"
            direction = "bearish" if net < 0 else "bullish"
            verdict = (f"NET {direction.upper()} ({strength}) — {len(bulls)} bullish vs "
                       f"{len(bears)} bearish signals, net lean {direction}")

    alignment = {"bullish": len(bulls), "bearish": len(bears), "neutral": len(neut),
                 "net_score": net, "verdict": verdict,
                 "weighting": ("empirical" if weight_set.calibrated else "equal"),
                 "weighting_note": weight_set.reason}

    if tensions:
        top = tensions[0]
        headline = f"⚠ {top['severity']} tension — {top['tension']}: {top['read']}"
    else:
        headline = verdict

    return {"stances": stances, "contradictions": tensions,
            "alignment": alignment, "headline": headline}


def _grouped_net(stances: dict[str, dict], weight_set) -> float:
    """Weighted net lean with correlated groups deflated by effective-N.

    Each layer's raw contribution is score×weight. For every correlation group,
    the group's summed contribution is scaled by (effective_n / n) where
    effective_n = n / (1 + (n-1)·rho) — so three co-moving 10-K signals count as
    ~1.7 independent votes at rho=0.6, not 3. Layers outside any group keep their
    full contribution. Direction/strength of each stance is untouched; this only
    changes how much the SUM lets correlated layers stack.
    """
    contrib = {k: st["score"] * weight_set.weight_for(k) for k, st in stances.items()}

    grouped_keys: set[str] = set()
    net = 0.0
    for members in _CORRELATION_GROUPS.values():
        present = [k for k in members if k in contrib]
        grouped_keys.update(present)
        n = len(present)
        if n == 0:
            continue
        group_sum = sum(contrib[k] for k in present)
        if n > 1:
            eff_n = n / (1.0 + (n - 1) * _GROUP_RHO)
            group_sum *= eff_n / n  # deflate co-moving votes toward one
        net += group_sum

    # independent (ungrouped) layers pass through at full weight
    net += sum(v for k, v in contrib.items() if k not in grouped_keys)
    return net


def _load_weights(horizon_days: int):
    """Fetch empirical layer weights, isolated so the weight system can never
    break detection. Any failure yields an all-1.0 (equal) WeightSet."""
    try:
        import layer_weights
        return layer_weights.empirical_weights(horizon_days=horizon_days, source="thesis")
    except Exception as exc:  # pragma: no cover - defensive
        import logging
        log = logging.getLogger(__name__)
        if isinstance(exc, ModuleNotFoundError):
            log.warning("layer_weights not built: contradiction layers use equal weights (%s)", exc)
        else:
            log.debug("layer weights unavailable: %s", exc)

        class _Equal:
            calibrated = False
            reason = f"weights unavailable: {exc}"

            def weight_for(self, _k):
                return 1.0
        return _Equal()


def _dir(net: float) -> str:
    if net > 0.5:
        return "bullish"
    if net < -0.5:
        return "bearish"
    return "neutral"


if __name__ == "__main__":
    import json
    import sys
    try:
        from dotenv import load_dotenv
        load_dotenv(override=True)
    except Exception:
        pass
    import intelligence_note
    t = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    bundle = intelligence_note._gather(t, 100_000.0)
    print(json.dumps(detect(bundle["layers"]), indent=2, default=str))
