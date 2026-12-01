import pytest
from src.silentguard.features import extract_features

def test_empty_string():
    result = extract_features('')
    assert result == {
        'uppercase_ratio': 0.0,
        'url_count': 0.0,
        'max_char_repeat': 0.0,
        'char_entropy': 0.0,
    }

def test_uppercase_ratio():
    assert extract_features('HELLO123!!!')['uppercase_ratio'] == 1.0
    assert extract_features('Hello')['uppercase_ratio'] == 0.2
    assert extract_features('123!!!')['uppercase_ratio'] == 0.0
    
def test_url_count():
    assert extract_features('http://a.com https://b.com www.c.com')['url_count'] == 3.0
    assert extract_features('Visit HTTPS://SPAM.COM')['url_count'] == 1.0
    assert extract_features('Wait...what?')['url_count'] == 0.0

def test_max_char_repeat():
    assert extract_features('aaaa')['max_char_repeat'] == 4.0
    assert extract_features('Hello')['max_char_repeat'] == 2.0
    assert extract_features('A')['max_char_repeat'] == 1.0
    assert extract_features('')['max_char_repeat'] == 0.0
    assert extract_features('123!!!')['max_char_repeat'] == 3.0

def test_char_entropy():
    assert extract_features('aaaa')['char_entropy'] == pytest.approx(0.0)
    assert extract_features('abab')['char_entropy'] == pytest.approx(1.0)
    assert extract_features('abcd')['char_entropy'] == pytest.approx(2.0)