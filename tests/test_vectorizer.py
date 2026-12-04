import math
import pytest

from silentguard.vectorizer import TfidfVectorizer, tokenize


def test_tokenize():
    assert tokenize("Free Money! 2026") == ["free", "money", "2026"]
    assert tokenize("don't stop") == ["don", "t", "stop"]
    assert tokenize("") == []


def test_fit_vocab_and_idf():
    vec = TfidfVectorizer().fit(["free money now", "meeting now"])
    assert vec.vocab == {"free": 0, "meeting": 1, "money": 2, "now": 3}
    assert vec.idf["now"] == pytest.approx(1.0)
    assert vec.idf["free"] == pytest.approx(math.log(3 / 2) + 1.0)
    assert vec.idf["meeting"] == pytest.approx(math.log(3 / 2) + 1.0)
    assert vec.idf["money"] == pytest.approx(math.log(3 / 2) + 1.0)


def test_duplicate_tokens_do_not_inflate_df():
    vec = TfidfVectorizer().fit(["free free free", "meeting"])
    assert vec.idf["free"] == pytest.approx(math.log(3 / 2) + 1.0)


def test_transform_oov_and_l2_norm():
    vec = TfidfVectorizer().fit(["free money now", "meeting now"])
    vectors = vec.transform(["now free crypto now"])
    assert len(vectors) == 1

    v = vectors[0]
    assert set(v.keys()) == {0, 3}

    w0 = math.log(3 / 2) + 1.0
    w3 = 2.0
    norm = math.sqrt(w0 * w0 + w3 * w3)
    assert v[0] == pytest.approx(w0 / norm)
    assert v[3] == pytest.approx(w3 / norm)
    assert math.sqrt(sum(val * val for val in v.values())) == pytest.approx(1.0)


def test_transform_empty_and_all_oov():
    vec = TfidfVectorizer().fit(["free money now", "meeting now"])
    assert vec.transform(["", "crypto giveaway"]) == [{}, {}]


def test_refit_resets_state_and_fit_transform():
    vec = TfidfVectorizer().fit(["free money"])
    vectors = vec.fit_transform(["hello world"])
    assert vec.vocab == {"hello": 0, "world": 1}
    assert "free" not in vec.vocab
    assert "free" not in vec.idf
    assert vectors == vec.transform(["hello world"])