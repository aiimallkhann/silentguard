# SilentGuard

Zero-dependency, offline Python spam and bot detection library built from first principles.

SilentGuard filters form submissions locally without CAPTCHAs or external API calls using a two-gate pipeline:

1. **Gate 1 — Deterministic Hard Rules (`rules.py`):** Blocks empty payloads, filled honeypot fields, and impossibly fast bot submissions in microseconds.
2. **Gate 2 — Local ML Engine (`features.py` + `vectorizer.py` + `model.py`):** Combines lexical signals (uppercase ratio, URL count, max character repetition, Shannon entropy) with a sparse pure-Python TF-IDF vectorizer and L2-regularized Logistic Regression to return a calibrated probability and actionable decision (`allow`, `review`, or `block`).

## Installation

```bash
pip install -e .