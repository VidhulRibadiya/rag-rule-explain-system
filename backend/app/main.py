"""
backend/app/main.py — COMPLETE FIXED VERSION
"""
import os
import logging
import httpx
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Starting RuleExplain — pre-loading resources...")
    from app.services.retrieval_service import (
        load_faiss_index, load_rules, load_bm25_index, load_cross_encoder_model
    )
    load_faiss_index()
    load_rules()
    load_bm25_index()
    load_cross_encoder_model()
    print("✅ All resources loaded — backend ready")
    yield
    print("🛑 Shutting down")

app = FastAPI(title="RuleExplain API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from app.routes.explain import router as explain_router
app.include_router(explain_router)


@app.get("/")
def root():
    return {"status": "online", "message": "RuleExplain API v2.0"}


@app.get("/health")
def health():
    """Liveness check."""
    return {"status": "ok"}


@app.get("/health/ready")
async def readiness():
    """Readiness check — verifies all dependencies are loaded."""
    from app.services.retrieval_service import _faiss_index, _rules, _bm25_index

    checks = {
        "faiss_loaded": _faiss_index is not None,
        "rules_loaded": bool(_rules),
        "bm25_loaded": _bm25_index is not None,
    }

    ollama_url = os.getenv("OLLAMA_URL", "http://ruleexplain-ollama:11434/api/generate")
    ollama_base = ollama_url.replace("/api/generate", "")
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{ollama_base}/api/tags")
            checks["ollama_reachable"] = r.status_code == 200
    except Exception:
        checks["ollama_reachable"] = False

    all_ok = all(checks.values())
    return JSONResponse(
        content={"status": "ready" if all_ok else "not_ready", "checks": checks},
        status_code=200 if all_ok else 503,
    )