from silentguard.rules import check_hard_rules
import pytest

def test_whitespace_text_is_blocked():
    whitespace = check_hard_rules(' \t\n')
    assert whitespace is not None
    assert whitespace.action == 'block'
    assert whitespace.score == 1.0
    assert 'empty_text' in whitespace.reasons
def test_clean_submission():
    result = check_hard_rules(text='Hello.', elapsed_ms=2000)
    assert result is None