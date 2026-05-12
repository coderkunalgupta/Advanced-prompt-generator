"""
Advanced Prompt Generator - FastAPI Backend + Neo-Brutalist Frontend
Production-grade REST API with integrated static file serving.

Endpoints:
    POST /enhance    - Enhance a raw prompt
    POST /analyze    - Analyze a prompt without enhancement
    GET  /health     - Health check
    GET  /metrics    - Usage metrics
    GET  /history    - Prompt history
    DELETE /history  - Clear history

Static files served at root for the neo-brutalist SPA.
"""

import os
import time
import json
from typing import Optional, List, Dict, Any
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, validator
from loguru import logger

from pipeline import PromptEnhancementPipeline


# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

APP_NAME = os.getenv("APP_NAME", "Advanced Prompt Generator API")
APP_VERSION = "1.0.0"
ENV = os.getenv("ENV", "production")
LOG_LEVEL = os.getenv("LOG_LEVEL", "info")
MAX_PROMPT_LENGTH = int(os.getenv("MAX_PROMPT_LENGTH", "10000"))
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "60"))
RATE_LIMIT_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW", "60"))
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
FRONTEND_DIR = os.getenv("FRONTEND_DIR", "frontend")


# ═══════════════════════════════════════════════════════════════
# LOGGING SETUP
# ═══════════════════════════════════════════════════════════════

logger.remove()
logger.add(
    "api.log",
    rotation="10 MB",
    retention="7 days",
    level=LOG_LEVEL.upper(),
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"
)


# ═══════════════════════════════════════════════════════════════
# RATE LIMITER (In-Memory Token Bucket)
# ═══════════════════════════════════════════════════════════════

@dataclass
class TokenBucket:
    max_tokens: int
    refill_rate: float
    tokens: float = field(default=0.0)
    last_refill: float = field(default_factory=time.time)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self):
        self.tokens = float(self.max_tokens)

    def allow_request(self, tokens_needed: int = 1) -> bool:
        with self._lock:
            now = time.time()
            elapsed = now - self.last_refill
            self.tokens = min(self.max_tokens, self.tokens + elapsed * self.refill_rate)
            self.last_refill = now

            if self.tokens >= tokens_needed:
                self.tokens -= tokens_needed
                return True
            return False

    def get_remaining(self) -> int:
        with self._lock:
            now = time.time()
            elapsed = now - self.last_refill
            self.tokens = min(self.max_tokens, self.tokens + elapsed * self.refill_rate)
            self.last_refill = now
            return int(self.tokens)

    def get_reset_time(self) -> float:
        with self._lock:
            if self.tokens >= 1:
                return time.time()
            deficit = 1 - self.tokens
            return time.time() + deficit / self.refill_rate


class RateLimiterStore:
    def __init__(self, max_tokens: int, refill_rate: float):
        self.max_tokens = max_tokens
        self.refill_rate = refill_rate
        self._buckets: Dict[str, TokenBucket] = {}
        self._lock = threading.Lock()
        self._cleanup_interval = 300
        self._last_cleanup = time.time()

    def get_bucket(self, key: str) -> TokenBucket:
        with self._lock:
            if key not in self._buckets:
                self._buckets[key] = TokenBucket(
                    max_tokens=self.max_tokens,
                    refill_rate=self.refill_rate
                )
            return self._buckets[key]

    def cleanup_old_buckets(self):
        with self._lock:
            now = time.time()
            if now - self._last_cleanup < self._cleanup_interval:
                return

            stale_keys = [
                k for k, bucket in self._buckets.items()
                if now - bucket.last_refill > 600
            ]
            for k in stale_keys:
                del self._buckets[k]

            self._last_cleanup = now
            if stale_keys:
                logger.debug(f"Cleaned up {len(stale_keys)} stale rate limit buckets")


rate_limiter = RateLimiterStore(
    max_tokens=RATE_LIMIT_REQUESTS,
    refill_rate=RATE_LIMIT_REQUESTS / RATE_LIMIT_WINDOW
)


# ═══════════════════════════════════════════════════════════════
# PYDANTIC MODELS
# ═══════════════════════════════════════════════════════════════

class EnhanceRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=MAX_PROMPT_LENGTH,
                        description="The raw user prompt to enhance")
    options: Optional[Dict[str, Any]] = Field(default_factory=dict,
                                               description="Enhancement options")

    @validator("prompt")
    def validate_prompt_not_empty(cls, v):
        if not v.strip():
            raise ValueError("Prompt cannot be empty or whitespace only")
        return v.strip()


class AnalyzeRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=MAX_PROMPT_LENGTH,
                        description="The raw user prompt to analyze")

    @validator("prompt")
    def validate_prompt_not_empty(cls, v):
        if not v.strip():
            raise ValueError("Prompt cannot be empty or whitespace only")
        return v.strip()


class ErrorResponse(BaseModel):
    detail: str
    error_type: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    timestamp: str
    uptime_seconds: float


class MetricsResponse(BaseModel):
    total_requests: int
    successful_requests: int
    failed_requests: int
    average_quality_score: float
    average_readability_score: float
    average_confidence_score: float
    domain_distribution: Dict[str, int]
    intent_distribution: Dict[str, int]
    uptime_seconds: float


class HistoryEntry(BaseModel):
    id: str
    timestamp: str
    prompt_preview: str
    domain: str
    quality_score: float


class HistoryResponse(BaseModel):
    entries: List[HistoryEntry]
    total: int


# ═══════════════════════════════════════════════════════════════
# METRICS TRACKING
# ═══════════════════════════════════════════════════════════════

class MetricsTracker:
    def __init__(self):
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        self.quality_scores: List[float] = []
        self.readability_scores: List[float] = []
        self.confidence_scores: List[float] = []
        self.domain_distribution: Dict[str, int] = defaultdict(int)
        self.intent_distribution: Dict[str, int] = defaultdict(int)
        self.start_time = time.time()
        self._lock = threading.Lock()

    def record(self, result: Dict[str, Any]):
        with self._lock:
            self.total_requests += 1
            if result.get("success"):
                self.successful_requests += 1
                analysis = result.get("analysis") or {}
                self.quality_scores.append(analysis.get("quality", 0))
                self.readability_scores.append(analysis.get("readability", 0))
                self.confidence_scores.append(analysis.get("confidence", 0))
                self.domain_distribution[analysis.get("domain", "unknown")] += 1
                self.intent_distribution[analysis.get("intent", "unknown")] += 1
            else:
                self.failed_requests += 1

    def get_metrics(self) -> Dict[str, Any]:
        with self._lock:
            avg_quality = sum(self.quality_scores) / len(self.quality_scores) if self.quality_scores else 0.0
            avg_readability = sum(self.readability_scores) / len(self.readability_scores) if self.readability_scores else 0.0
            avg_confidence = sum(self.confidence_scores) / len(self.confidence_scores) if self.confidence_scores else 0.0

            return {
                "total_requests": self.total_requests,
                "successful_requests": self.successful_requests,
                "failed_requests": self.failed_requests,
                "average_quality_score": round(avg_quality, 2),
                "average_readability_score": round(avg_readability, 2),
                "average_confidence_score": round(avg_confidence, 2),
                "domain_distribution": dict(self.domain_distribution),
                "intent_distribution": dict(self.intent_distribution),
                "uptime_seconds": round(time.time() - self.start_time, 2)
            }


metrics_tracker = MetricsTracker()


# ═══════════════════════════════════════════════════════════════
# FASTAPI APPLICATION
# ═══════════════════════════════════════════════════════════════

app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description="Production-grade AI prompt enhancement engine with integrated neo-brutalist frontend.",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if ENV == "production":
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["*"])


# ═══════════════════════════════════════════════════════════════
# RATE LIMITING MIDDLEWARE
# ═══════════════════════════════════════════════════════════════

@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    client_ip = request.client.host if request.client else "unknown"
    bucket = rate_limiter.get_bucket(client_ip)

    if not bucket.allow_request():
        retry_after = max(1, int(bucket.get_reset_time() - time.time()))
        logger.warning(f"Rate limit exceeded for {client_ip}")
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={
                "detail": "Rate limit exceeded. Please slow down.",
                "retry_after_seconds": retry_after
            },
            headers={
                "Retry-After": str(retry_after),
                "X-RateLimit-Limit": str(RATE_LIMIT_REQUESTS),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(int(bucket.get_reset_time()))
            }
        )

    response = await call_next(request)
    response.headers["X-RateLimit-Limit"] = str(RATE_LIMIT_REQUESTS)
    response.headers["X-RateLimit-Remaining"] = str(bucket.get_remaining())
    response.headers["X-RateLimit-Reset"] = str(int(bucket.get_reset_time()))
    return response


# ═══════════════════════════════════════════════════════════════
# REQUEST LOGGING MIDDLEWARE
# ═══════════════════════════════════════════════════════════════

@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    start = time.time()
    client_ip = request.client.host if request.client else "unknown"

    logger.info(f"→ {request.method} {request.url.path} from {client_ip}")

    try:
        response = await call_next(request)
        duration = (time.time() - start) * 1000
        logger.info(f"← {request.method} {request.url.path} {response.status_code} ({duration:.1f}ms)")
        return response
    except Exception as e:
        duration = (time.time() - start) * 1000
        logger.error(f"← {request.method} {request.url.path} ERROR ({duration:.1f}ms): {e}")
        raise


# ═══════════════════════════════════════════════════════════════
# ERROR HANDLERS
# ═══════════════════════════════════════════════════════════════

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.warning(f"HTTPException {exc.status_code}: {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(detail=str(exc.detail)).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            detail="Internal server error. Please try again later.",
            error_type=type(exc).__name__
        ).dict()
    )


# ═══════════════════════════════════════════════════════════════
# PIPELINE INSTANCE
# ═══════════════════════════════════════════════════════════════

pipeline = PromptEnhancementPipeline()


# ═══════════════════════════════════════════════════════════════
# API ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    return HealthResponse(
        status="healthy",
        version=APP_VERSION,
        environment=ENV,
        timestamp=datetime.utcnow().isoformat() + "Z",
        uptime_seconds=round(time.time() - metrics_tracker.start_time, 2)
    )


@app.get("/api/metrics", response_model=MetricsResponse, tags=["System"])
async def get_metrics():
    return MetricsResponse(**metrics_tracker.get_metrics())


@app.post("/api/enhance", tags=["Prompt"])
async def enhance(request: EnhanceRequest):
    rate_limiter.cleanup_old_buckets()

    try:
        result = pipeline.process(request.prompt, request.options)
        metrics_tracker.record(result)

        if not result.get("success"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=result.get("error", "Enhancement failed")
            )

        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Enhancement failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Enhancement processing error: {str(e)}"
        )


@app.post("/api/analyze", tags=["Prompt"])
async def analyze(request: AnalyzeRequest):
    rate_limiter.cleanup_old_buckets()

    try:
        from pipeline.router import DomainRouter
        from pipeline.classifier import IntentClassifier, ComplexityEstimator
        router = DomainRouter()
        classifier = IntentClassifier()
        estimator = ComplexityEstimator()
        
        domain = router.route(request.prompt)
        intent = classifier.extract_intent(request.prompt)
        complexity = estimator.estimate(request.prompt)
        
        analysis = {
            "domain": domain,
            "intent": intent,
            "complexity": complexity,
            "char_count": len(request.prompt),
            "word_count": len(request.prompt.split())
        }

        return {
            "success": True,
            "analysis": analysis,
            "metadata": {
                "version": APP_VERSION,
                "timestamp": datetime.utcnow().isoformat() + "Z"
            }
        }
    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analysis processing error: {str(e)}"
        )


@app.get("/api/history", response_model=HistoryResponse, tags=["History"])
async def get_history(limit: int = 50):
    history = pipeline.get_history()
    entries = history[-limit:] if limit > 0 else history
    
    mapped_entries = []
    for e in entries:
        analysis = e.get("analysis") or {}
        mapped_entries.append({
            "id": e.get("id", str(time.time())),
            "timestamp": e.get("timestamp", ""),
            "prompt_preview": e.get("prompt_preview", ""),
            "domain": analysis.get("domain", "unknown"),
            "quality_score": analysis.get("quality", 0.0)
        })
        
    return HistoryResponse(
        entries=[HistoryEntry(**me) for me in mapped_entries],
        total=len(history)
    )


@app.delete("/api/history", tags=["History"])
async def clear_history():
    pipeline.clear_history()
    logger.info("History cleared via API")
    return {"success": True, "message": "History cleared"}


# ═══════════════════════════════════════════════════════════════
# STATIC FILES / FRONTEND SERVING
# ═══════════════════════════════════════════════════════════════

# Resolve frontend directory relative to this file
_frontend_path = Path(__file__).parent.parent.parent / FRONTEND_DIR
if not _frontend_path.exists():
    _frontend_path = Path(FRONTEND_DIR)

if _frontend_path.exists():
    app.mount("/ui", StaticFiles(directory=str(_frontend_path), html=True), name="frontend")
    logger.info(f"Serving frontend from: {_frontend_path} at /ui")
else:
    logger.warning(f"Frontend directory not found: {_frontend_path}")
