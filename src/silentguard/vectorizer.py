from collections import Counter
import math
import re

TOKEN_PATTERN = re.compile(r'[a-z0-9]+')


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


class TfidfVectorizer:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: dict[str, float] = {}

    def fit(self, documents: list[str]) -> "TfidfVectorizer":
        self.vocab = {}
        self.idf = {}
        n_docs = len(documents)
        doc_freq: dict[str, int] = {}

        for doc in documents:
            for token in set(tokenize(doc)):
                doc_freq[token] = doc_freq.get(token, 0) + 1

        for idx, token in enumerate(sorted(doc_freq)):
            self.vocab[token] = idx
            self.idf[token] = math.log((1 + n_docs) / (1 + doc_freq[token])) + 1.0

        return self

    def transform(self, documents: list[str]) -> list[dict[int, float]]:
        vectors: list[dict[int, float]] = []

        for doc in documents:
            counts = Counter(tokenize(doc))
            weights = {
                self.vocab[token]: count * self.idf[token]
                for token, count in counts.items()
                if token in self.vocab
            }
            norm = math.sqrt(sum(val * val for val in weights.values()))
            if norm > 0:
                weights = {idx: val / norm for idx, val in weights.items()}
            vectors.append(weights)

        return vectors

    def fit_transform(self, documents: list[str]) -> list[dict[int, float]]:
        return self.fit(documents).transform(documents)