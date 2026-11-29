from silentguard.types import CheckResult

def check_hard_rules(
    text: str,
    elapsed_ms: int | None = None,
    honeypot: str = '',
    min_elapsed_ms: int = 500,
) -> CheckResult | None:
    if elapsed_ms is not None and 0 > elapsed_ms:
        raise ValueError(f'Elapsed ms {elapsed_ms} must be non-negative.')
    if min_elapsed_ms < 0:
        raise ValueError(f'Min Elapsed ms {min_elapsed_ms} must be non-negative.')
    reasons: list[str] = []
    if not text.strip():
        reasons.append('empty_text')
    if honeypot.strip():
        reasons.append('honeypot_filled')
    if elapsed_ms is not None and elapsed_ms < min_elapsed_ms:
        reasons.append('submitted_too_fast')
    if reasons:
        return CheckResult(score=1.0, action='block', reasons=tuple(reasons))
    
    return None