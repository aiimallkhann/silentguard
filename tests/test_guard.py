import pytest

from silentguard import SilentGuard


TRAIN_TEXTS = [
    "BUY FREE CRYPTO NOW http://scam.com",
    "CLICK HERE CLAIM FREE MONEY WINNER http://win.biz",
    "URGENT FREE BITCOIN PRIZE CLAIM NOW http://bit.ly/x",
    "LIMITED OFFER WIN FREE CASH http://cash.net",
    "FREE BONUS CRYPTO INVESTMENT http://invest.io",
    "Hi, can we reschedule our meeting to Tuesday?",
    "Thanks for sending the project report yesterday.",
    "Let me know when you are available for a quick call.",
    "Here are the notes from our database class.",
    "Could you review my pull request when you have time?",
]
TRAIN_LABELS = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]


def test_unfitted_guard_raises(tmp_path):
    guard = SilentGuard()
    with pytest.raises(RuntimeError):
        guard.check("Hello")
    with pytest.raises(RuntimeError):
        guard.save(tmp_path / "model.json")


def test_invalid_config_raises():
    with pytest.raises(ValueError):
        SilentGuard(review_threshold=0.8, block_threshold=0.5)
    with pytest.raises(ValueError):
        SilentGuard(review_threshold=-0.1)
    with pytest.raises(ValueError):
        SilentGuard(block_threshold=1.1)
    with pytest.raises(ValueError):
        SilentGuard(min_elapsed_ms=-1)


def test_gate1_blocks_before_ml():
    guard = SilentGuard().fit(TRAIN_TEXTS, TRAIN_LABELS)

    empty = guard.check("   ", elapsed_ms=2000)
    assert empty.action == "block"
    assert empty.score == 1.0
    assert "empty_text" in empty.reasons

    bot = guard.check("Thanks for the meeting notes.", elapsed_ms=2000, honeypot="bot")
    assert bot.action == "block"
    assert "honeypot_filled" in bot.reasons

    fast = guard.check("Thanks for the meeting notes.", elapsed_ms=100)
    assert fast.action == "block"
    assert "submitted_too_fast" in fast.reasons


def test_gate2_blocks_spam_and_allows_ham():
    guard = SilentGuard().fit(TRAIN_TEXTS, TRAIN_LABELS)

    spam = guard.check("CLAIM FREE CRYPTO NOW http://spam.org", elapsed_ms=2500)
    assert spam.action == "block"
    assert spam.score >= guard.block_threshold
    assert "contains_url" in spam.reasons
    assert "high_uppercase" in spam.reasons

    ham = guard.check("Thanks for the meeting notes about the project.", elapsed_ms=2500)
    assert ham.action == "allow"
    assert ham.score < guard.review_threshold
    assert ham.reasons == ()


def test_review_zone():
    guard = SilentGuard(review_threshold=0.4, block_threshold=0.7).fit(
        ["spam", "safe"], [1, 0]
    )
    result = guard.check("word", elapsed_ms=2000)
    assert result.score == pytest.approx(0.5)
    assert result.action == "review"
    assert result.reasons == ("ml_spam_score",)


def test_save_and_load_roundtrip(tmp_path):
    guard = SilentGuard().fit(TRAIN_TEXTS, TRAIN_LABELS)
    model_path = tmp_path / "silentguard.json"
    guard.save(model_path)

    loaded = SilentGuard.load(model_path)
    samples = [
        "CLAIM FREE CRYPTO NOW http://spam.org",
        "Thanks for sending the project report.",
    ]
    for sample in samples:
        orig = guard.check(sample, elapsed_ms=2000)
        restored = loaded.check(sample, elapsed_ms=2000)
        assert restored.action == orig.action
        assert restored.score == pytest.approx(orig.score)
        assert restored.reasons == orig.reasons