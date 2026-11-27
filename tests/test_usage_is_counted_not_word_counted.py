"""Usage is the engine's own count, else an ESTIMATE marked as one -- never words.

A word count reported 229K "tokens" for a 485K-token prompt of code and docs
(2026-11-27), whenever a stream was cut before the engine's usage arrived.
"""
import types

from codai.api.text import _estimate_text_tokens as _estimate_tokens, _usage_or_estimate


def _mgr(usage):
    return types.SimpleNamespace(get_last_usage=lambda: usage)


def test_the_engines_own_usage_wins():
    u = _usage_or_estimate(_mgr({"prompt_tokens": 485114, "completion_tokens": 512,
                                 "cached_tokens": 431314}), "x" * 10, "y" * 10)
    assert u == {"prompt_tokens": 485114, "completion_tokens": 512,
                 "cached_tokens": 431314, "estimated": False}


def test_without_engine_usage_it_estimates_tokens_and_says_so():
    code = "def f(x):\n    return x.path.rsplit('/', 1)[-1]  # basename\n" * 1000
    u = _usage_or_estimate(_mgr({}), code, "short answer")
    assert u["estimated"] is True
    # ~4 chars per token, not words (code has far more tokens than words)
    assert u["prompt_tokens"] == _estimate_tokens(code) == (len(code) + 3) // 4
    assert u["prompt_tokens"] > len(code.split())


def test_a_manager_without_usage_support_still_gets_an_estimate():
    u = _usage_or_estimate(object(), "abcd" * 100, "")
    assert u["prompt_tokens"] == 100 and u["completion_tokens"] == 0 and u["estimated"]


def test_empty_text_is_zero():
    assert _estimate_tokens("") == 0
