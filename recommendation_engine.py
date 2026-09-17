"""Holistic recommendation — blends fundamental + technical into a verdict.

Rebuilt 2026-09-14 to the interface app.py/mcp_server.py call:
    HolisticRecommendation(fundamental=fund_result, technical=tech_result,
                           fundamental_weight=0.5, technical_weight=0.5)
Attributes app.py reads:
    .overall_score  float -1..+1     (weighted blend)
    .recommendation str              ("STRONG BUY".."STRONG SELL")
    .confidence     str              ("High"/"Medium"/"Low")
    .score_color    str              (hex for the UI)
    .fundamental    passthrough      (the FundamentalResult)
    .technical      passthrough      (the TechnicalResult)
    .get(...)       dict-style access helper

This is the fast quantitative blend. The richer 7-pillar narrative verdict is a
separate object produced by reasoning_engine.ReasoningEngine.synthesize().
"""

from __future__ import annotations

from typing import Any


_ACTIONS = [
    (0.40, "STRONG BUY", "#00C853"),
    (0.12, "BUY", "#66BB6A"),
    (-0.12, "HOLD", "#FFD54F"),
    (-0.40, "SELL", "#FF8A65"),
    (-1.01, "STRONG SELL", "#FF1744"),
]


class HolisticRecommendation:
    def __init__(self, fundamental, technical,
                 fundamental_weight: float = 0.5,
                 technical_weight: float = 0.5):
        self.fundamental = fundamental
        self.technical = technical
        self.fundamental_weight = fundamental_weight
        self.technical_weight = technical_weight

        f = getattr(fundamental, "overall_score", 0.0) or 0.0
        t = getattr(technical, "overall_score", 0.0) or 0.0
        wsum = fundamental_weight + technical_weight or 1.0
        self.overall_score = round(
            (f * fundamental_weight + t * technical_weight) / wsum, 3
        )

        self.recommendation, self.score_color = self._classify(self.overall_score)
        self.confidence = self._confidence(f, t)

    @staticmethod
    def _classify(score: float):
        for threshold, label, color in _ACTIONS:
            if score >= threshold:
                return label, color
        return "STRONG SELL", "#FF1744"

    @staticmethod
    def _confidence(f: float, t: float) -> str:
        """High when both legs agree strongly; Low when they conflict."""
        agree = (f >= 0) == (t >= 0)
        strength = (abs(f) + abs(t)) / 2
        if agree and strength > 0.35:
            return "High"
        if not agree and strength > 0.3:
            return "Low"          # fundamental/technical conflict
        if strength > 0.18:
            return "Medium"
        return "Low"

    # dict-style access some call sites use
    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to_dict(self) -> dict:
        """Serializable scalar verdict fields. NOT a dataclass, so
        dataclasses.asdict() would raise — callers use this instead. The
        nested fundamental/technical results are serialized separately by
        their own asdict() at the report level, so they're omitted here."""
        return {
            "overall_score": self.overall_score,
            "recommendation": self.recommendation,
            "confidence": self.confidence,
            "score_color": self.score_color,
            "fundamental_weight": self.fundamental_weight,
            "technical_weight": self.technical_weight,
        }

    def __repr__(self) -> str:
        return (f"<HolisticRecommendation {self.recommendation} "
                f"score={self.overall_score:+.2f} conf={self.confidence}>")
