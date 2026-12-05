import json
import pytest

from silentguard.model import LogisticRegression, sigmoid


def test_sigmoid_values_and_stability():
    assert sigmoid(0.0) == pytest.approx(0.5)
    assert sigmoid(1000.0) == pytest.approx(1.0)
    assert sigmoid(-1000.0) == pytest.approx(0.0)


def test_fit_separates_spam_and_ham():
    X = [
        {0: 1.0},
        {0: 0.9, 1: 0.2},
        {2: 1.0},
        {2: 0.8, 3: 0.5},
    ]
    y = [1, 1, 0, 0]

    model = LogisticRegression(learning_rate=0.5, epochs=200, l2=1e-4).fit(X, y)
    probs = model.predict_proba(X)

    assert probs[0] > 0.8
    assert probs[1] > 0.8
    assert probs[2] < 0.2
    assert probs[3] < 0.2
    assert model.predict(X) == y


def test_unseen_and_empty_features():
    model = LogisticRegression().fit([{0: 1.0}, {1: 1.0}], [1, 0])
    baseline = sigmoid(model.bias)

    assert model.predict_proba_one({}) == pytest.approx(baseline)
    assert model.predict_proba_one({999: 5.0}) == pytest.approx(baseline)


def test_l2_regularization_shrinks_weights():
    X = [{0: 1.0}, {1: 1.0}]
    y = [1, 0]

    unreg = LogisticRegression(learning_rate=0.5, epochs=200, l2=0.0).fit(X, y)
    reg = LogisticRegression(learning_rate=0.5, epochs=200, l2=1.0).fit(X, y)

    unreg_norm = sum(w * w for w in unreg.weights.values())
    reg_norm = sum(w * w for w in reg.weights.values())
    assert reg_norm < unreg_norm


def test_json_roundtrip():
    X = [{0: 1.0, 2: 0.5}, {1: 1.0}]
    y = [1, 0]

    model = LogisticRegression().fit(X, y)
    raw_json = json.dumps(model.to_dict())
    restored = LogisticRegression.from_dict(json.loads(raw_json))

    assert restored.bias == pytest.approx(model.bias)
    assert restored.weights == model.weights
    assert restored.predict_proba(X) == pytest.approx(model.predict_proba(X))


def test_invalid_inputs():
    with pytest.raises(ValueError):
        LogisticRegression(learning_rate=0.0)
    with pytest.raises(ValueError):
        LogisticRegression(epochs=0)
    with pytest.raises(ValueError):
        LogisticRegression(l2=-0.1)

    model = LogisticRegression()
    with pytest.raises(ValueError):
        model.fit([], [])
    with pytest.raises(ValueError):
        model.fit([{0: 1.0}], [1, 0])
    with pytest.raises(ValueError):
        model.fit([{0: 1.0}], [2])
    with pytest.raises(ValueError):
        model.predict([{0: 1.0}], threshold=1.5)