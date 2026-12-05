import math
from typing import Any

def sigmoid (z: float) -> float:
    if z >= 0:
        return 1.0/(1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)

class LogisticRegression:
    def __init__(self, learning_rate: float = 0.5, epochs: int = 200, l2: float = 1e-4):
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive")
        if epochs <= 0:
            raise ValueError("Epochs must be positive")
        if l2 < 0:
            raise ValueError("L2 must be non-negative")
        
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.weights: dict[int, float] = {}
        self.bias: float = 0.0
        
    def fit(self, X: list[dict[int, float]], y: list[int]) -> "LogisticRegression":
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and have the same length")
        if any(label not in (0, 1) for label in y):
            raise ValueError("y must contain only 0 or 1")

        feature_indices = {idx for row in X for idx in row}
        self.weights = {idx: 0.0 for idx in feature_indices}
        self.bias = 0.0
        n = len(X)

        for _ in range(self.epochs):
            grad_w = {idx: 0.0 for idx in self.weights}
            grad_b = 0.0

            for row, label in zip(X, y):
                error = self.predict_proba_one(row) - label
                grad_b += error
                for idx, val in row.items():
                    grad_w[idx] += error * val

            self.bias -= self.learning_rate * (grad_b / n)
            for idx in self.weights:
                self.weights[idx] -= self.learning_rate * (
                    grad_w[idx] / n + self.l2 * self.weights[idx]
                )

        return self
        
    def predict_proba_one (self, x: dict[int, float]) -> float:
        z = self.bias
        for idx, val in x.items():
            z += self.weights.get(idx, 0.0) * val
        return sigmoid(z)
    def predict_proba (self, X: list[dict[int, float]]) -> list[float]:
        return [self.predict_proba_one(x) for x in X]
    def predict(self, X: list[dict[int, float]], threshold: float = 0.5) -> list[int]:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError ("Threshold must be between 0.0 and 1.0")
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]
    def to_dict (self) -> dict[str, any]:
        return {
            'learning_rate': self.learning_rate,
            'epochs': self.epochs,
            'l2': self.l2,
            'bias': self.bias,
            'weights': {str(idx): weight for idx, weight in sorted(self.weights.items())},
        }
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'LogisticRegression':
        model = cls(
            learning_rate = float(data['learning_rate']),
            epochs=int(data['epochs']),
            l2=float(data['l2']),
        )
        model.bias = float(data['bias'])
        model.weights = {int(k): float(v) for k, v in data['weights'].items()}
        return model