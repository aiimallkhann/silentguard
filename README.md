# SilentGuard

[![CI](https://github.com/aiimallkhann/silentguard/actions/workflows/ci.yml/badge.svg)](https://github.com/aiimallkhann/silentguard/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/silentguard-ml)](https://pypi.org/project/silentguard-ml/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)

A zero-dependency, two-gate spam and bot detection library built from scratch in pure Python, paired with a FastAPI serving layer.

* **PyPI:** [pypi.org/project/silentguard-ml](https://pypi.org/project/silentguard-ml/)
* **Live API Docs:** [silentguard-black.vercel.app/docs](https://silentguard-black.vercel.app/docs)

---

## Architecture

Every submission passes through two sequential gates:

1. **Gate 1 — Deterministic Hard Rules (`rules.py`)**
   Immediately blocks obvious bots in microseconds before ML runs:
   * Empty or whitespace-only text (`empty_text`)
   * Filled hidden honeypot field (`honeypot_filled`)
   * Impossible submission speed below `min_elapsed_ms` (`submitted_too_fast`)

2. **Gate 2 — From-Scratch ML Pipeline (`features.py`, `vectorizer.py`, `model.py`)**
   * Extracts 4 scaled lexical signals: `uppercase_ratio`, `url_count`, `max_char_repeat`, and Shannon `char_entropy`
   * Vectorizes text with a pure-Python sparse `TfidfVectorizer` (smoothed IDF + L2 normalization)
   * Scores the combined feature vector with an L2-regularized `LogisticRegression` classifier trained via batch gradient descent
   * Maps the calibrated probability to three configurable decision zones (`allow`, `review`, `block`) with human-readable `reasons` and safe JSON persistence (no `pickle`)

---

## Installation

```bash
pip install silentguard-ml
```

*(The PyPI distribution is `silentguard-ml`; the Python import name is `silentguard`.)*

---

## Quickstart

```python
from silentguard import SilentGuard

texts = [
    "Hi, can we reschedule our meeting to Thursday?",
    "Thanks for sending over the project files.",
    "CLAIM FREE CRYPTO NOW [http://spam.org](http://spam.org)",
    "URGENT WINNER click www.free-money.biz now!!!",
]
labels = [0, 0, 1, 1]

guard = SilentGuard().fit(texts, labels)

result = guard.check(
    "CLAIM FREE CRYPTO NOW [http://spam.org](http://spam.org)",
    elapsed_ms=2000,
    honeypot="",
)

print(result.action)
print(round(result.score, 4))
print(result.reasons)

guard.save("model.json")
loaded = SilentGuard.load("model.json")
```

---

## Live REST API

The serving layer (`app/main.py`) loads the trained `artifacts/model.json` once at startup via FastAPI `lifespan` and exposes `/health` and `/check`.

### Health Check

```bash
curl [https://silentguard-black.vercel.app/health](https://silentguard-black.vercel.app/health)
```

```json
{
  "status": "ok",
  "vocab_size": 193
}
```

### Check a Message

```bash
curl -X POST [https://silentguard-black.vercel.app/check](https://silentguard-black.vercel.app/check) \
  -H "Content-Type: application/json" \
  -d '{"text": "CLAIM FREE CRYPTO NOW [http://spam.org](http://spam.org)", "elapsed_ms": 2000}'
```

```json
{
  "score": 0.942353050848089,
  "action": "block",
  "reasons": [
    "contains_url",
    "high_uppercase",
    "token:free",
    "token:crypto",
    "token:claim"
  ]
}
```

Interactive Swagger UI is available at **[silentguard-black.vercel.app/docs](https://silentguard-black.vercel.app/docs)**.

---

## Local Development

```bash
git clone [https://github.com/aiimallkhann/silentguard.git](https://github.com/aiimallkhann/silentguard.git)
cd silentguard
python -m venv .venv
```

Activate `.venv`, install the package in editable mode, and run the 29-test suite:

```bash
pip install -e .
pip install pytest
pytest -v
```

### Train Artifact & Run API Locally

```bash
pip install -r requirements-api.txt
python scripts/train.py
uvicorn app.main:app --reload
```

### Run with Docker

```bash
docker build -t silentguard-api .
docker run -p 8000:8000 silentguard-api
```

---

## Project Structure

```text
silentguard/
├── .github/workflows/ci.yml
├── app/main.py
├── artifacts/model.json
├── scripts/train.py
├── src/silentguard/
│   ├── __init__.py
│   ├── features.py
│   ├── guard.py
│   ├── model.py
│   ├── rules.py
│   ├── types.py
│   └── vectorizer.py
├── tests/
├── Dockerfile
├── pyproject.toml
├── requirements.txt
├── requirements-api.txt
└── vercel.json
```