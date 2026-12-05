import json
from pathlib import Path
from typing import Any

from silentguard.features import extract_features
from silentguard.model import LogisticRegression
from silentguard.rules import check_hard_rules
from silentguard.types import CheckResult
from silentguard.vectorizer import TfidfVectorizer

class SilentGuard:
    def __init__(
        self,
        review_threshold: float = 0.4,
        block_threshold: float = 0.7,
        min_elapsed_ms: int = 500,
        learning_rate: float = 0.5,
        epochs: int = 200,
        l2: float = 1e-4
    ) -> None:
        if not 0.0 <= review_threshold <= block_threshold <= 1.0:
            raise ValueError("Thresholds must satisfy 0.0 <= review_threshold <= block_threshold <= 1.0")
        if min_elapsed_ms < 0:
            raise ValueError("min_elapsed_ms must be non-negative")
        self.review_threshold = review_threshold
        self.block_threshold = block_threshold
        self.min_elapsed_ms = min_elapsed_ms
        self.vectorizer = TfidfVectorizer()
        self.model = LogisticRegression(
            learning_rate=learning_rate,
            epochs=epochs,
            l2=l2,
        )
        self._fitted = False
        
    def _combine(
        self,
        tfidf_vec: dict[int, float],
        feats: dict[str, float],
    ) -> dict[int, float]:
        combined = dict(tfidf_vec)
        offset = len(self.vectorizer.vocab)
        scaled = (
            feats["uppercase_ratio"],
            min(feats["url_count"], 5.0) / 5.0,
            min(feats["max_char_repeat"], 10.0) / 10.0,
            min(feats["char_entropy"], 6.0) / 6.0,
        )
        for i, val in enumerate(scaled):
            if val != 0.0:
                combined[offset + i] = val
        return combined
    
    def _reasons(
        self,
        tfidf_vec: dict[int, float],
        feats: dict[str, float],
        action: str,
    ) -> tuple[str, ...]:
        if action == "allow":
            return ()

        reasons: list[str] = []
        if feats["url_count"] >= 1.0:
            reasons.append("contains_url")
        if feats["uppercase_ratio"] >= 0.6:
            reasons.append("high_uppercase")
        if feats["max_char_repeat"] >= 4.0:
            reasons.append("repeated_chars")

        idx_to_token = {idx: tok for tok, idx in self.vectorizer.vocab.items()}
        contributions = [
            (self.model.weights.get(idx, 0.0) * val, idx_to_token[idx])
            for idx, val in tfidf_vec.items()
            if self.model.weights.get(idx, 0.0) * val > 0.0
        ]
        contributions.sort(reverse=True)
        for _, token in contributions[:3]:
            reasons.append(f"token:{token}")

        if not reasons:
            reasons.append("ml_spam_score")

        return tuple(reasons)

    def fit(self, texts: list[str], labels: list[int]) -> "SilentGuard":
        if not texts or len(texts) != len(labels):
            raise ValueError("texts and labels must be non-empty and have the same length")

        tfidf_vectors = self.vectorizer.fit_transform(texts)
        combined_vectors = [
            self._combine(vec, extract_features(text))
            for vec, text in zip(tfidf_vectors, texts)
        ]
        self.model.fit(combined_vectors, labels)
        self._fitted = True
        return self

    def check(
        self,
        text: str,
        elapsed_ms: int | None = None,
        honeypot: str = "",
    ) -> CheckResult:
        if not self._fitted:
            raise RuntimeError("SilentGuard must be fitted or loaded before calling check()")

        rule_kwargs: dict[str, Any] = {
            "honeypot": honeypot,
            "min_elapsed_ms": self.min_elapsed_ms,
        }
        if elapsed_ms is not None:
            rule_kwargs["elapsed_ms"] = elapsed_ms

        hard_result = check_hard_rules(text, **rule_kwargs)
        if hard_result is not None:
            return hard_result

        tfidf_vec = self.vectorizer.transform([text])[0]
        feats = extract_features(text)
        combined = self._combine(tfidf_vec, feats)
        score = self.model.predict_proba_one(combined)

        if score >= self.block_threshold:
            action = "block"
        elif score >= self.review_threshold:
            action = "review"
        else:
            action = "allow"

        return CheckResult(
            score=score,
            action=action,
            reasons=self._reasons(tfidf_vec, feats, action),
        )

    def save(self, path: str | Path) -> None:
        if not self._fitted:
            raise RuntimeError("Cannot save an unfitted SilentGuard")

        payload = {
            "review_threshold": self.review_threshold,
            "block_threshold": self.block_threshold,
            "min_elapsed_ms": self.min_elapsed_ms,
            "vocab": self.vectorizer.vocab,
            "idf": self.vectorizer.idf,
            "model": self.model.to_dict(),
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SilentGuard":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        guard = cls(
            review_threshold=float(payload["review_threshold"]),
            block_threshold=float(payload["block_threshold"]),
            min_elapsed_ms=int(payload["min_elapsed_ms"]),
        )
        guard.vectorizer.vocab = {str(k): int(v) for k, v in payload["vocab"].items()}
        guard.vectorizer.idf = {str(k): float(v) for k, v in payload["idf"].items()}
        guard.model = LogisticRegression.from_dict(payload["model"])
        guard._fitted = True
        return guard