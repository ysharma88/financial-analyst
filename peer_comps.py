"""Peer comparable company analysis.

Fetches the top peers from the same sector, pulls their key valuation/
profitability multiples, and ranks the subject stock relative to them.
Uses the existing StockScreener infrastructure (yf.Sector).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np
import yfinance as yf

from sector_taxonomy import PEER_OVERRIDES  # single source of truth for curated peer sets

logger = logging.getLogger(__name__)


@dataclass
class PeerStock:
    ticker: str
    name: str
    price: Optional[float] = None
    market_cap: Optional[float] = None
    pe_trailing: Optional[float] = None
    pe_forward: Optional[float] = None
    ev_ebitda: Optional[float] = None
    ps_ratio: Optional[float] = None
    pb_ratio: Optional[float] = None
    peg_ratio: Optional[float] = None
    roe: Optional[float] = None
    net_margin: Optional[float] = None
    revenue_growth: Optional[float] = None
    gross_margin: Optional[float] = None
    debt_to_equity: Optional[float] = None
    is_subject: bool = False   # True = the stock being analyzed


@dataclass
class PeerCompsResult:
    subject_ticker: str
    sector: str
    peers: List[PeerStock] = field(default_factory=list)
    # Percentile ranks for subject (0=lowest, 100=highest in peer group).
    # Only populated for metrics that clear MIN_PEERS_FOR_RANK clean peers —
    # a percentile over 3 dirty names is noise, so it is suppressed rather than
    # emitted as false precision.
    percentile_ranks: dict = field(default_factory=dict)
    # Sector medians
    medians: dict = field(default_factory=dict)
    # Per-metric clean sample size (n peers with a usable value) behind each
    # rank/median — lets downstream layers judge how much to trust the number.
    sample_sizes: dict = field(default_factory=dict)
    # Overall confidence in this comps set: HIGH / MEDIUM / LOW / INSUFFICIENT.
    confidence: str = "INSUFFICIENT"
    # Metrics that were computed but SUPPRESSED for thin samples (for transparency).
    suppressed: list = field(default_factory=list)
    error: str = ""


# Curated peer overrides (PEER_OVERRIDES) now live in sector_taxonomy.py so
# peer_comps and data_fetcher share one definition — imported at top of file.

# A percentile is only meaningful over enough clean comparables. Below this many
# non-null, positive peer values for a metric, the rank is statistical noise and
# is SUPPRESSED (not emitted). Chosen conservatively: with 5 peers each added
# name moves a percentile by 20 points, so <5 gives resolution coarser than the
# signal. Medians are shown from 3+ (a median is far more robust than a rank).
MIN_PEERS_FOR_RANK = 5
MIN_PEERS_FOR_MEDIAN = 3

MULTIPLES = [
    ("pe_trailing",    "P/E (TTM)"),
    ("pe_forward",     "Fwd P/E"),
    ("ev_ebitda",      "EV/EBITDA"),
    ("ps_ratio",       "P/S"),
    ("pb_ratio",       "P/B"),
    ("peg_ratio",      "PEG"),
    ("roe",            "ROE"),
    ("net_margin",     "Net Margin"),
    ("gross_margin",   "Gross Margin"),
    ("revenue_growth", "Rev Growth"),
    ("debt_to_equity", "D/E"),
]


class PeerComparator:

    def compare(
        self,
        subject_ticker: str,
        subject_info: dict,
        sector: str,
        max_peers: int = 8,
    ) -> PeerCompsResult:
        result = PeerCompsResult(subject_ticker=subject_ticker.upper(), sector=sector)

        # Build subject PeerStock from already-fetched info dict
        subj = self._build_from_info(subject_ticker.upper(), subject_info)
        subj.is_subject = True

        # Fetch sector peers — use manual override if available for this ticker
        override_tickers = PEER_OVERRIDES.get(subject_ticker.upper())
        if override_tickers:
            peers = self._fetch_peers_by_tickers(override_tickers)
        else:
            peers = self._fetch_peers(sector, subject_ticker, max_peers)
        if not peers:
            result.error = "Could not fetch peer data (rate limit or unsupported sector)"
            result.peers = [subj]
            return result

        result.peers = [subj] + peers

        # Compute medians and percentile ranks for subject — but only where the
        # clean sample is large enough to make the number mean something.
        for field_name, _ in MULTIPLES:
            vals = [getattr(p, field_name) for p in peers
                    if getattr(p, field_name) is not None
                    and getattr(p, field_name) > 0]
            n = len(vals)
            result.sample_sizes[field_name] = n
            if n < MIN_PEERS_FOR_MEDIAN:
                continue
            result.medians[field_name] = float(np.median(vals))
            subj_val = getattr(subj, field_name)
            if subj_val is not None and subj_val > 0:
                if n < MIN_PEERS_FOR_RANK:
                    # Median is robust enough to show, but a percentile over this
                    # few names is noise — suppress the rank, keep the transparency.
                    result.suppressed.append(field_name)
                    continue
                # For valuation multiples lower = better; for margins/growth higher = better
                lower_is_better = field_name in ("pe_trailing", "pe_forward", "ev_ebitda",
                                                  "ps_ratio", "pb_ratio", "peg_ratio", "debt_to_equity")
                all_vals = vals + [subj_val]
                rank = sorted(all_vals).index(subj_val) / (len(all_vals) - 1) * 100 if len(all_vals) > 1 else 50
                result.percentile_ranks[field_name] = round(100 - rank if lower_is_better else rank, 1)

        result.confidence = self._confidence(len(peers), result.percentile_ranks)
        return result

    @staticmethod
    def _confidence(n_peers: int, ranks: dict) -> str:
        """Overall trust in the comps set from peer count + how many metrics
        cleared the rank floor. A rich, clean set is HIGH; a thin/dirty one is
        LOW or INSUFFICIENT — so callers never treat 3-name noise as a verdict."""
        ranked = len(ranks)
        if n_peers >= 8 and ranked >= 6:
            return "HIGH"
        if n_peers >= 5 and ranked >= 3:
            return "MEDIUM"
        if n_peers >= MIN_PEERS_FOR_MEDIAN:
            return "LOW"
        return "INSUFFICIENT"

    def _build_from_info(self, ticker: str, info: dict) -> PeerStock:
        return PeerStock(
            ticker=ticker,
            name=info.get("longName", ticker),
            price=info.get("currentPrice") or info.get("regularMarketPrice"),
            market_cap=info.get("marketCap"),
            pe_trailing=info.get("trailingPE"),
            pe_forward=info.get("forwardPE"),
            ev_ebitda=info.get("enterpriseToEbitda"),
            ps_ratio=info.get("priceToSalesTrailing12Months"),
            pb_ratio=info.get("priceToBook"),
            peg_ratio=info.get("pegRatio"),
            roe=info.get("returnOnEquity"),
            net_margin=info.get("profitMargins"),
            gross_margin=info.get("grossMargins"),
            revenue_growth=info.get("revenueGrowth"),
            debt_to_equity=info.get("debtToEquity"),
        )

    def _fetch_peers_by_tickers(self, tickers: list[str]) -> List[PeerStock]:
        peers = []
        for sym in tickers:
            try:
                info = yf.Ticker(sym).info
                if not info or not isinstance(info, dict):
                    continue
                p = self._build_from_info(sym, info)
                if p.market_cap and p.market_cap > 0:
                    peers.append(p)
                time.sleep(0.3)
            except Exception as e:
                logger.debug("Override peer fetch failed for %s: %s", sym, e)
                continue
        return peers

    def _fetch_peers(self, sector: str, exclude_ticker: str, max_peers: int) -> List[PeerStock]:
        from stock_screener import SECTOR_KEYS
        sector_key = SECTOR_KEYS.get(sector)
        if not sector_key:
            return []
        try:
            yf_sector = yf.Sector(sector_key)
            top_df = yf_sector.top_companies
            if top_df is None or len(top_df) == 0:
                return []
        except Exception as e:
            logger.warning("Peer sector fetch failed: %s", e)
            return []

        peers = []
        exclude = exclude_ticker.upper()
        for sym in top_df.index.tolist():
            if sym.upper() == exclude:
                continue
            if len(peers) >= max_peers:
                break
            try:
                info = yf.Ticker(sym).info
                if not info or not isinstance(info, dict):
                    continue
                p = self._build_from_info(sym, info)
                if p.market_cap and p.market_cap > 0:
                    peers.append(p)
                time.sleep(0.3)
            except Exception as e:
                logger.debug("Peer fetch failed for %s: %s", sym, e)
                continue
        return peers
