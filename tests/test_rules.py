import pytest

from silentguard.rules import check_hard_rules


def test_whitespace_text_is_blocked():
    result = check_hard_rules(' \t\n')
    assert result is not None
    assert result.action == 'block'
    assert result.score == 1.0
    assert 'empty_text' in result.reasons


def test_clean_submission():
    result = check_hard_rules('Hello, I have a question.', elapsed_ms=2000)
    assert result is None


def test_honeypot_filled():
    result = check_hard_rules('Hello, I have a question.', honeypot='http://bot.com')
    assert result is not None
    assert result.action == 'block'
    assert result.score == 1.0
    assert 'honeypot_filled' in result.reasons


def test_timing_boundary():
    too_fast = check_hard_rules('Hello, I have a question.', elapsed_ms=499)
    assert too_fast is not None
    assert too_fast.action == 'block'
    assert too_fast.score == 1.0
    assert 'submitted_too_fast' in too_fast.reasons

    on_boundary = check_hard_rules('Hello, I have a question.', elapsed_ms=500)
    assert on_boundary is None


def test_multiple_triggers():
    result = check_hard_rules('   ', elapsed_ms=100, honeypot='bot')
    assert result is not None
    assert result.action == 'block'
    assert result.score == 1.0
    assert 'empty_text' in result.reasons
    assert 'honeypot_filled' in result.reasons
    assert 'submitted_too_fast' in result.reasons


def test_invalid_inputs():
    with pytest.raises(ValueError):
        check_hard_rules('Hello.', elapsed_ms=-1)

    with pytest.raises(ValueError):
        check_hard_rules('Hello.', min_elapsed_ms=-1)