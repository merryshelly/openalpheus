"""Qwen4-35B-A3B-FP8 native NEXTN smoke alias onboarding pins.

Live evidence: memory/projects/inference-rig/qwen4-canary/evidence/
20261206T122552Z-nextn-native-smoke. Native 1,048,576 context and direct
nonstream/stream NEXTN 3/1/4 requests verified 2026-12-06. Vision remains
fail-closed until a synthetic-image wire probe proves it.
"""
from types import SimpleNamespace

from openalph.provider import (
    _MODEL_PRICING,
    _model_output_cap,
    _sampling_profile,
    model_context_window,
    model_supports_vision,
)

MODEL = "qwen4-35b-a3b-fp8-native-eval"


def test_native_context_and_output_cap():
    assert model_context_window(MODEL) == 1_048_576
    assert _model_output_cap(MODEL) is None


def test_vision_fails_closed_until_probed():
    cfg = SimpleNamespace(model_vision={}, model_aliases={})
    assert model_supports_vision(MODEL, cfg) is False


def test_served_sampling_defaults_and_no_penalties():
    profile = _sampling_profile(MODEL)
    assert profile.temperature == 1.0
    assert profile.top_p == 0.95
    assert profile.frequency_penalty is None
    assert profile.presence_penalty is None


def test_local_pricing_is_explicit_zero_including_cache():
    assert _MODEL_PRICING["qwen4blackwell"][MODEL] == {
        "input": 0.0,
        "output": 0.0,
        "cached_input": 0.0,
    }


def test_existing_qwen38_window_unchanged():
    assert model_context_window("qwen38-27b-fp8") == 262_144
