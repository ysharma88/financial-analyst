"""Contract regression net for the interface-mismatch bug class.

The recurring failure in this codebase: an analyzer module's result *shape*
drifts away from what app.py / mcp_server.py dereference via DIRECT dotted
access, and it crashes at runtime with AttributeError (getattr-guarded sites
degrade silently instead, hiding the drift until a direct-access site hits it).

This test freezes the contract. For each result type it asserts that every
attribute the UI reads via direct (unguarded) access exists on a default
instance, and that non-dataclass results still serialize cleanly for the MCP
server (which JSON-encodes via dataclasses.asdict / __dict__).

Run:  cd "<the dir holding the analyzer modules>" && python -m pytest tests/ -q
      (or plain: python tests/test_result_contracts.py)

If you add/remove an attribute the UI reads directly, update the CONTRACTS map
below in the same commit — that's the point: the contract is explicit.
"""
from __future__ import annotations
import dataclasses
import json
import os
import sys

# The analyzer modules live in this file's parent dir and import each other flat
# (`from technical_analysis import ...`), so put that dir on sys.path whether we're
# run via pytest or directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# result_class_import -> attributes app.py/mcp_server.py read via DIRECT access.
# (getattr(obj, "x", default) sites are intentionally NOT listed — they can't crash.)
def _contracts():
    from technical_analysis import SRLevel, TechnicalResult
    from institutional_risk import GexRead, InstRiskResult
    from options_analysis import OptionsResult
    from quality_scores import QualityResult
    from dcf_model import DCFResult
    from credit_conditions import CreditConditionsResult

    return {
        # S/R table (app.py ~3131) + chart (app.py ~894) read these directly.
        SRLevel: ["price", "kind", "strength", "method"],
        # institutional panel (app.py ~3593) reads gex.* directly after a None-check.
        GexRead: ["above_flip", "total_gex", "gamma_flip", "regime_label"],
        InstRiskResult: ["gex", "smart_money", "credit", "overall_signal"],
        # options panel — OI fields must exist (may be None) so "N/A vs 0" is honest.
        OptionsResult: ["avg_iv", "iv_rank", "max_pain_price", "signal",
                        "total_call_oi", "total_put_oi", "error"],
        # forensic cross-check reads beneish_m; note field must exist for disclosure.
        QualityResult: ["beneish_m", "beneish_flag", "beneish_note", "altman_z"],
        DCFResult: ["intrinsic_value", "valuation_label", "wacc",
                    "assumptions_note", "error"],
        CreditConditionsResult: ["credit_score", "financial_conditions_signal", "summary"],
    }


def _instantiate(cls):
    """Build an instance supplying any required positional args as 0.0 — we only
    care that the attributes exist, not their values."""
    try:
        return cls()
    except TypeError:
        import inspect
        sig = inspect.signature(cls)
        kwargs = {
            name: 0.0
            for name, p in sig.parameters.items()
            if p.default is inspect.Parameter.empty
            and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        }
        return cls(**kwargs)


def test_result_shapes_have_ui_attributes():
    missing = []
    for cls, attrs in _contracts().items():
        inst = _instantiate(cls)
        for a in attrs:
            if not hasattr(inst, a):
                missing.append(f"{cls.__name__}.{a}")
    assert not missing, "UI reads attributes the result doesn't define: " + ", ".join(missing)


def test_holistic_recommendation_serializes_without_asdict():
    """C-1 guard: HolisticRecommendation is NOT a dataclass, so dataclasses.asdict()
    raises. It must expose to_dict() and that must be JSON-serializable — this is
    exactly what mcp_server.py:analyze_stock relies on."""
    from recommendation_engine import HolisticRecommendation

    class _Leg:
        overall_score = 0.2

    rec = HolisticRecommendation(_Leg(), _Leg())
    assert not dataclasses.is_dataclass(rec), \
        "if this becomes a dataclass, switch mcp_server back to asdict() and update this test"
    d = rec.to_dict()
    json.dumps(d)  # must not raise
    for k in ("overall_score", "recommendation", "confidence", "score_color"):
        assert k in d, f"to_dict() dropped {k}"


def test_all_asdict_targets_are_dataclasses():
    """Every result the MCP server passes to dataclasses.asdict() must actually be
    a dataclass. HolisticRecommendation is the deliberate exception (uses to_dict)."""
    for cls in _contracts():
        assert dataclasses.is_dataclass(cls), f"{cls.__name__} must be a @dataclass"


if __name__ == "__main__":
    test_result_shapes_have_ui_attributes()
    test_holistic_recommendation_serializes_without_asdict()
    test_all_asdict_targets_are_dataclasses()
    print("all result-contract tests passed")
