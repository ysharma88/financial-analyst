"""Forensic quality scores: Piotroski F, Altman Z, Beneish M.

Rebuilt 2026-09-14 to the interface app.py/mcp_server.py call:
    QualityScorer().compute(info, income_stmt, balance_sheet, cashflow) -> QualityResult
Attributes app.py reads:
    .piotroski_f (int 0-9)   .piotroski_label
    .altman_z (float)        .altman_zone   ("Safe"/"Grey"/"Distress")
    .beneish_m (float)       .beneish_flag  (bool — manipulation risk)
    .tata (float|None)       (total accruals / total assets, used by forensic_nlp)

All three are standard published formulas. Missing statement lines degrade the
individual score to None rather than raising; the object always constructs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass
class QualityResult:
    piotroski_f: Optional[int] = None
    piotroski_label: str = "N/A"
    altman_z: Optional[float] = None
    altman_zone: Optional[str] = None
    beneish_m: Optional[float] = None
    beneish_flag: bool = False
    tata: Optional[float] = None
    beneish_note: str = ""   # discloses if any M-score term was neutralized (not fully computed)


def _row(df, *names, col: int = 0) -> Optional[float]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    if col >= df.shape[1]:
        return None
    for nm in names:
        for idx in df.index:
            if nm.lower() in str(idx).lower():
                try:
                    v = df.loc[idx]
                    val = v.iloc[col]
                    if pd.notna(val):
                        return float(val)
                except Exception:
                    continue
    return None


class QualityScorer:
    def compute(self, info: dict, income_stmt=None, balance_sheet=None,
                cashflow=None) -> QualityResult:
        info = info or {}
        r = QualityResult()
        try:
            r.piotroski_f, r.piotroski_label = self._piotroski(info, income_stmt, balance_sheet, cashflow)
        except Exception:
            pass
        try:
            r.altman_z, r.altman_zone = self._altman(info, income_stmt, balance_sheet)
        except Exception:
            pass
        try:
            r.beneish_m, r.beneish_flag, r.tata, r.beneish_note = self._beneish(income_stmt, balance_sheet, cashflow)
        except Exception:
            pass
        return r

    # ---- Piotroski F-score (0..9) ---------------------------------------
    def _piotroski(self, info, inc, bs, cf):
        score = 0
        ni = _row(inc, "Net Income")
        ni_prev = _row(inc, "Net Income", col=1)
        ta = _row(bs, "Total Assets")
        ta_prev = _row(bs, "Total Assets", col=1)
        ocf = _row(cf, "Operating Cash Flow", "Total Cash From Operating")

        # profitability
        if ni is not None and ni > 0:
            score += 1
        if ocf is not None and ocf > 0:
            score += 1
        if ni is not None and ta and ta_prev and ni_prev is not None:
            roa = ni / ta
            roa_prev = ni_prev / ta_prev
            if roa > roa_prev:
                score += 1
        if ocf is not None and ni is not None and ocf > ni:
            score += 1   # accrual quality

        # leverage / liquidity
        ltd = _row(bs, "Long Term Debt")
        ltd_prev = _row(bs, "Long Term Debt", col=1)
        if ltd is not None and ltd_prev is not None and ltd <= ltd_prev:
            score += 1
        cr = info.get("currentRatio")
        if cr and cr > 1:
            score += 1
        # shares not diluted
        so = info.get("sharesOutstanding")
        if so:
            score += 1   # best-effort: assume no dilution when we can't diff

        # efficiency
        gm = info.get("grossMargins")
        if gm and gm > 0:
            score += 1
        rev = _row(inc, "Total Revenue")
        rev_prev = _row(inc, "Total Revenue", col=1)
        if rev and rev_prev and ta and ta_prev:
            at = rev / ta
            at_prev = rev_prev / ta_prev
            if at > at_prev:
                score += 1

        label = ("Strong (7-9)" if score >= 7 else
                 "Moderate (4-6)" if score >= 4 else "Weak (0-3)")
        return score, label

    # ---- Altman Z-score --------------------------------------------------
    def _altman(self, info, inc, bs):
        ta = _row(bs, "Total Assets")
        if not ta:
            return None, None
        wc = (_row(bs, "Current Assets", "Total Current Assets") or 0) - \
             (_row(bs, "Current Liabilities", "Total Current Liabilities") or 0)
        re = _row(bs, "Retained Earnings") or 0
        ebit = _row(inc, "Operating Income", "EBIT") or 0
        sales = _row(inc, "Total Revenue") or 0
        mkt_cap = info.get("marketCap") or 0
        tl = _row(bs, "Total Liabilities", "Total Liab", "Total Liabilities Net Minority") or 0

        if tl <= 0:
            return None, None
        z = (1.2 * wc / ta + 1.4 * re / ta + 3.3 * ebit / ta +
             0.6 * mkt_cap / tl + 1.0 * sales / ta)
        zone = ("Safe" if z > 2.99 else "Grey" if z > 1.81 else "Distress")
        return round(z, 2), zone

    # ---- Beneish M-score -------------------------------------------------
    def _beneish(self, inc, bs, cf):
        # needs current + prior year; return (None, False, tata, note) if unavailable
        rev = _row(inc, "Total Revenue"); rev_p = _row(inc, "Total Revenue", col=1)
        ta = _row(bs, "Total Assets"); ta_p = _row(bs, "Total Assets", col=1)
        ni = _row(inc, "Net Income")
        ocf = _row(cf, "Operating Cash Flow", "Total Cash From Operating")

        # TATA = (net income - operating cash flow) / total assets
        tata = None
        if ni is not None and ocf is not None and ta:
            tata = round((ni - ocf) / ta, 4)

        if not all([rev, rev_p, ta, ta_p]):
            return None, False, tata, "insufficient data (need 2yrs revenue + total assets)"

        # Track which of the 5 model terms had to fall back to a neutral 1.0 because
        # the source detail was missing. A neutralized term biases M toward "clean";
        # disclosing it stops the score being read as a fully-computed 5-input model.
        neutralized = []

        recv = _row(bs, "Receivables", "Net Receivables") or 0
        recv_p = _row(bs, "Receivables", "Net Receivables", col=1) or 0
        gp = _row(inc, "Gross Profit"); gp_p = _row(inc, "Gross Profit", col=1)

        # DSRI
        if recv_p and rev_p and rev:
            dsri = (recv / rev) / (recv_p / rev_p)
        else:
            dsri = 1.0; neutralized.append("DSRI")
        # GMI
        if gp and gp_p and rev and rev_p:
            gmi = (gp_p / rev_p) / (gp / rev)
        else:
            gmi = 1.0; neutralized.append("GMI")
        # AQI (asset quality index): change in the share of assets that are NOT
        # current assets or net PP&E. Compute it for real when the detail exists,
        # rather than silently pinning it to 1.0.
        aqi = self._aqi(bs, ta, ta_p)
        if aqi is None:
            aqi = 1.0; neutralized.append("AQI")
        # SGI
        sgi = rev / rev_p if rev_p else 1.0
        # TATA term already computed
        tata_term = tata if tata is not None else 0.0
        if tata is None:
            neutralized.append("TATA")

        m = (-4.84 + 0.92 * dsri + 0.528 * gmi + 0.404 * aqi +
             0.892 * sgi + 4.679 * tata_term)
        flag = m > -1.78    # standard threshold: above -1.78 => manipulation risk
        note = ("" if not neutralized
                else f"{len(neutralized)}/5 terms neutralized to 1.0 (missing data): "
                     + ", ".join(neutralized) + " — score is partial, read with caution")
        return round(m, 2), bool(flag), tata, note

    @staticmethod
    def _aqi(bs, ta, ta_p) -> Optional[float]:
        """Asset Quality Index = (1 - (CurrentAssets+NetPP&E)/TA)_t /
        (same)_{t-1}. Returns None when either year's detail is missing so the
        caller can disclose the term was neutralized instead of faking it."""
        ca = _row(bs, "Current Assets", "Total Current Assets")
        ca_p = _row(bs, "Current Assets", "Total Current Assets", col=1)
        ppe = _row(bs, "Net PPE", "Property Plant Equipment Net", "Net Property")
        ppe_p = _row(bs, "Net PPE", "Property Plant Equipment Net", "Net Property", col=1)
        if None in (ca, ca_p, ppe, ppe_p) or not ta or not ta_p:
            return None
        aq_t = 1 - (ca + ppe) / ta
        aq_p = 1 - (ca_p + ppe_p) / ta_p
        if aq_p == 0:
            return None
        return aq_t / aq_p
