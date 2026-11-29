from dataclasses import dataclass
from typing import Literal

Action = Literal['allow', 'review', 'block']

@dataclass(frozen=True)
class CheckResult:
    score: float
    action: Action
    reasons: tuple[str, ...] = ()
    
    def __post_init__(self):
        if not (0.0 <= self.score <= 1.0):
            raise ValueError (f'Score must be between 0.0 and 1.0. {self.score}')
        if self.action not in ('allow', 'review', 'block'):
            raise ValueError(f'Invalid action: {self.action}')