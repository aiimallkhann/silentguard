from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from silentguard import SilentGuard

MODEL_PATH = Path(
    os.getenv("SILENTGUARD_MODEL_PATH", str(ROOT_DIR / "artifacts" / "model.json"))
)


class CheckRequest(BaseModel):
    text: str
    elapsed_ms: int | None = Field(default=None, ge=0)
    honeypot: str = ""


class CheckResponse(BaseModel):
    score: float
    action: str
    reasons: list[str]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.guard = SilentGuard.load(MODEL_PATH)
    yield


app = FastAPI(title="SilentGuard API", version="0.1.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict[str, object]:
    guard: SilentGuard = app.state.guard
    return {
        "status": "ok",
        "vocab_size": len(guard.vectorizer.vocab),
    }


@app.post("/check", response_model=CheckResponse)
def check(payload: CheckRequest) -> CheckResponse:
    guard: SilentGuard = app.state.guard
    result = guard.check(
        text=payload.text,
        elapsed_ms=payload.elapsed_ms,
        honeypot=payload.honeypot,
    )
    return CheckResponse(
        score=result.score,
        action=result.action,
        reasons=list(result.reasons),
    )