"""Production-provider compatibility pins for Qwen4 on canonical blackwell.

The evaluation alias used provider key ``qwen4blackwell`` and deliberately left
reasoning effort unwired. Production uses provider key ``blackwell``; the
Qwen3.8-specific always-explicit effort branch must not silently change that
contract. Pricing must remain explicit local-zero in the new namespace.
"""
import logging

import pytest

from openalph.provider import (
    Usage,
    _build_openai_kwargs,
    _MODEL_PRICING,
    compute_cost,
)

MODEL = "qwen4-35b-a3b-fp8-native-eval"


def _kwargs(level: str):
    return _build_openai_kwargs(
        api_model=MODEL,
        system="sys",
        provider_messages=[{"role": "user", "content": "hi"}],
        provider_tools=None,
        max_tokens=1024,
        thinking_level=level,
        quirks=["reasoning_replay"],
        provider_key="blackwell",
    )


@pytest.mark.parametrize("level", ["off", "low", "medium", "high", "xhigh", "max"])
def test_blackwell_qwen4_reasoning_effort_remains_unwired(level, caplog):
    """No Qwen3.8 effort map may leak into Qwen4 production requests."""
    with caplog.at_level(logging.WARNING):
        kw = _kwargs(level)
    assert "reasoning_effort" not in kw.get("extra_body", {})
    assert "reasoning" not in kw.get("extra_body", {})
    assert not [r for r in caplog.records if "reasoning_effort" in r.message]


def test_blackwell_qwen38_effort_map_unchanged():
    kw = _build_openai_kwargs(
        api_model="qwen38-27b-fp8",
        system="sys",
        provider_messages=[{"role": "user", "content": "hi"}],
        provider_tools=None,
        max_tokens=1024,
        thinking_level="high",
        quirks=["reasoning_replay"],
        provider_key="blackwell",
    )
    assert kw["extra_body"]["reasoning_effort"] == "medium"


def test_qwen4blackwell_legacy_provider_also_leaves_effort_unwired():
    kw = _build_openai_kwargs(
        api_model=MODEL,
        system="sys",
        provider_messages=[{"role": "user", "content": "hi"}],
        provider_tools=None,
        max_tokens=1024,
        thinking_level="high",
        quirks=["reasoning_replay"],
        provider_key="qwen4blackwell",
    )
    assert "reasoning_effort" not in kw.get("extra_body", {})


def test_canonical_blackwell_pricing_is_explicit_zero_including_cache():
    assert _MODEL_PRICING["blackwell"][MODEL] == {
        "input": 0.0,
        "output": 0.0,
        "cached_input": 0.0,
    }
    result = compute_cost(
        MODEL,
        Usage(input_tokens=11, output_tokens=7, cache_read_tokens=5,
              cache_creation_tokens=0),
        provider_key="blackwell",
        provider_type="openai",
    )
    assert result.priced is True
    assert result.cost_usd == 0.0
    assert result.unpriced_tokens == 0


def test_legacy_qwen4blackwell_pricing_compatibility_unchanged():
    result = compute_cost(
        MODEL,
        Usage(input_tokens=11, output_tokens=7, cache_read_tokens=5,
              cache_creation_tokens=0),
        provider_key="qwen4blackwell",
        provider_type="openai",
    )
    assert result.priced is True
    assert result.cost_usd == 0.0
    assert result.unpriced_tokens == 0
