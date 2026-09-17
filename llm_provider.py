"""LLM provider seam — engine-agnostic text synthesis.

WHY THIS EXISTS
---------------
The research-synthesis layer (intelligence_note.py, and eventually news_sentiment /
forensic_nlp) should not be welded to one vendor's SDK and model string. This
module is the single seam every "have an LLM write this" call goes through, so
the engine is a configuration choice, not a code change.

Resolution (first match wins):
  1. LLM_PROVIDER env — explicit override: "anthropic" | "openai" | "none".
  2. Auto-detect by which key is present: ANTHROPIC_API_KEY, then OPENAI_API_KEY.
  3. Nothing configured => complete() returns None, and callers fall back to
     their deterministic template. No engine is ever assumed.

Model is likewise config, not hardcode:
  * LLM_MODEL env overrides everything.
  * else a sane per-provider default (kept aligned with the rest of the app).

"OpenAI-compatible" covers most alternatives with zero extra code: set
OPENAI_BASE_URL to point the OpenAI client at Ollama, Groq, Together, vLLM,
LM Studio, or an Azure/OpenAI-compatible gateway. So "don't tie me to a specific
engine" holds for local and third-party engines too.

Everything is best-effort and lazy-imported: a missing SDK, missing key, or API
error yields None, never an exception.

API:
    complete(prompt, *, system=None, max_tokens=1200, temperature=0.3, model=None) -> str | None
    active_provider() -> str | None          # which provider will be used
    describe() -> str                          # e.g. "anthropic:claude-opus-4-7"
    status() -> dict                           # diagnostics: what's configured
"""
from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

# per-provider default model (LLM_MODEL env overrides). Kept consistent with the
# models already used elsewhere in the app so behavior doesn't silently shift.
_DEFAULT_MODELS = {
    "anthropic": "claude-opus-4-7",
    "openai": "gpt-4o",
}


def active_provider() -> Optional[str]:
    """Resolve which provider to use, or None if nothing is configured."""
    explicit = os.getenv("LLM_PROVIDER", "").strip().lower()
    if explicit:
        return None if explicit in ("none", "off", "disabled") else explicit
    if os.getenv("ANTHROPIC_API_KEY", "").strip():
        return "anthropic"
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "openai"
    return None


def _model_for(provider: str, override: Optional[str]) -> str:
    return (override or os.getenv("LLM_MODEL", "").strip()
            or _DEFAULT_MODELS.get(provider, ""))


def describe() -> str:
    p = active_provider()
    if not p:
        return "none"
    return f"{p}:{_model_for(p, None) or '?'}"


def status() -> dict:
    """Diagnostics: what's configured, without leaking key values."""
    def _set(k):  # bool without exposing the value
        return bool(os.getenv(k, "").strip())
    p = active_provider()
    return {
        "active_provider": p,
        "active_model": _model_for(p, None) if p else None,
        "resolved_from": ("LLM_PROVIDER" if os.getenv("LLM_PROVIDER", "").strip()
                          else "auto-detect" if p else "unconfigured"),
        "keys_present": {
            "ANTHROPIC_API_KEY": _set("ANTHROPIC_API_KEY"),
            "OPENAI_API_KEY": _set("OPENAI_API_KEY"),
        },
        "openai_base_url": os.getenv("OPENAI_BASE_URL", "").strip() or None,
        "llm_model_override": os.getenv("LLM_MODEL", "").strip() or None,
        "note": ("Set LLM_PROVIDER to force a provider, LLM_MODEL to force a model, "
                 "OPENAI_BASE_URL to target an OpenAI-compatible engine (Ollama/Groq/etc.). "
                 "If nothing is set, synthesis falls back to deterministic templates."),
    }


# ── provider adapters (lazy-imported; never raise) ─────────────────────────────
def _complete_anthropic(prompt, system, max_tokens, temperature, model) -> Optional[str]:
    import anthropic
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not key:
        return None
    client = anthropic.Anthropic(api_key=key)
    kwargs = {"model": model, "max_tokens": max_tokens, "temperature": temperature,
              "messages": [{"role": "user", "content": prompt}]}
    if system:
        kwargs["system"] = system
    resp = client.messages.create(**kwargs)
    return resp.content[0].text.strip()


def _complete_openai(prompt, system, max_tokens, temperature, model) -> Optional[str]:
    # Covers OpenAI proper and any OpenAI-compatible endpoint via OPENAI_BASE_URL
    # (Ollama, Groq, Together, vLLM, LM Studio, Azure-compatible gateways).
    from openai import OpenAI
    key = os.getenv("OPENAI_API_KEY", "").strip() or "not-needed-for-local"
    base = os.getenv("OPENAI_BASE_URL", "").strip() or None
    client = OpenAI(api_key=key, base_url=base) if base else OpenAI(api_key=key)
    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
    resp = client.chat.completions.create(
        model=model, max_tokens=max_tokens, temperature=temperature, messages=messages)
    return (resp.choices[0].message.content or "").strip()


_ADAPTERS = {
    "anthropic": _complete_anthropic,
    "openai": _complete_openai,
    # alias: an explicitly "openai-compatible" provider routes through the same adapter
    "openai-compatible": _complete_openai,
}


def complete(prompt: str, *, system: Optional[str] = None, max_tokens: int = 1200,
             temperature: float = 0.3, model: Optional[str] = None) -> Optional[str]:
    """Generate text from the configured engine. None if unconfigured or on error.

    Callers should treat None as 'no LLM available' and use their own fallback.
    """
    provider = active_provider()
    if not provider:
        return None
    adapter = _ADAPTERS.get(provider)
    if not adapter:
        logger.debug("Unknown LLM_PROVIDER %r; supported: %s", provider, list(_ADAPTERS))
        return None
    resolved_model = _model_for(provider, model)
    if not resolved_model:
        logger.debug("No model resolved for provider %s", provider)
        return None
    try:
        return adapter(prompt, system, max_tokens, temperature, resolved_model)
    except Exception as exc:
        logger.debug("LLM completion via %s failed: %s", provider, exc)
        return None


if __name__ == "__main__":
    import json, sys
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        print("provider:", describe())
        out = complete("Reply with exactly: OK", max_tokens=20)
        print("completion:", repr(out))
    else:
        print(json.dumps(status(), indent=2))
