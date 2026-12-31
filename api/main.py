"""FastAPI backend for personalized fit prediction, cross-brand sizing, NLP search, and analytics."""

from __future__ import annotations

import json
import logging
import math
from contextlib import asynccontextmanager
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fit_intel.analytics.ecommerce import build_analytics_overview, compute_product_fit_summary
from fit_intel.config import settings
from fit_intel.db.mongo import FeedbackStore
from fit_intel.models.predictor import FitPredictor
from fit_intel.nlp.review_search import ReviewSearchIndex, summarize_aspects
from fit_intel.recommender.cross_brand import compare_across_brands, load_size_charts, to_inches
from fit_intel.security import (
    SlidingWindowRateLimiter,
    configure_safe_logging,
    verify_admin_token,
)

configure_safe_logging(settings.log_level)
logger = logging.getLogger("api.main")

predictor = FitPredictor(settings.artifacts_dir)
search_index = ReviewSearchIndex(settings.faiss_dir)
feedback_store = FeedbackStore(
    uri=settings.mongodb_uri,
    db_name=settings.mongodb_db_name,
    timeout_ms=settings.mongodb_server_selection_timeout_ms,
    connect_timeout_ms=settings.mongodb_connect_timeout_ms,
    socket_timeout_ms=settings.mongodb_socket_timeout_ms,
    max_pool_size=settings.mongodb_max_pool_size,
    min_pool_size=settings.mongodb_min_pool_size,
    max_idle_time_ms=settings.mongodb_max_idle_time_ms,
    app_name=settings.mongodb_app_name,
)
rate_limiter = SlidingWindowRateLimiter(
    max_requests=settings.rate_limit_requests,
    window_seconds=settings.rate_limit_window_seconds,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_safe_logging(settings.log_level)
    logger.info(
        "API starting (env=%s, mongo_target=%s, db=%s)",
        settings.app_env,
        feedback_store.target_display,
        settings.mongodb_db_name,
    )
    yield
    feedback_store.close()
    logger.info("API shutdown complete")


app = FastAPI(
    title="Cross-Brand Clothing Fit Intelligence API",
    version="0.2.0",
    description=(
        "Personalized fit prediction, chart-based cross-brand size comparison, "
        "NLP/FAISS review retrieval, and analytics."
    ),
    lifespan=lifespan,
)

cors_origins = settings.parsed_cors_origins()
if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Admin-Token"],
    )


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    path = request.url.path
    # Apply rate limiting to non-probe endpoints
    if settings.rate_limit_enabled and path not in {"/health", "/ready", "/openapi.json", "/docs"}:
        client_host = request.client.host if request.client else "unknown"
        allowed, retry_after = rate_limiter.check(client_host)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please retry shortly."},
                headers={"Retry-After": str(retry_after)},
            )

    try:
        response = await call_next(request)
    except Exception as exc:
        # Handle here so the ASGI server cannot log an unredacted traceback.
        return await unhandled_exception_handler(request, exc)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if path.startswith("/feedback") or path.startswith("/predict"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError):
    # Never echo request bodies, extra fields or non-finite input in a 422.
    return JSONResponse(status_code=422, content={"detail": "Invalid request. Check fields, units and ranges."})


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception):
    # Never leak tracebacks, filesystem paths, or DB connection strings to clients
    logger.error("Unhandled API error (type=%s)", type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error."},
    )


def _check_finite(v: float | None) -> float | None:
    if v is not None and not math.isfinite(v):
        raise ValueError("Measurement must be a finite number.")
    return v


class FitPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    waist: float | None = Field(default=None, ge=18, le=170)
    hips: float | None = Field(default=None, ge=25, le=200)
    bust: float | None = Field(default=None, ge=24, le=170)
    bra_size: float | None = Field(default=None, ge=26, le=56)
    height: float | None = Field(default=None, ge=48, le=220)
    shoe_size_us: float | None = Field(default=None, ge=3, le=16)
    size_num: float = Field(default=8.0, ge=0, le=50)
    unit: Literal["in", "cm"] = "in"
    cup_size: str = Field(default="unknown", max_length=16)
    category: str = Field(default="dresses", max_length=64)
    item_id: str | None = Field(default=None, max_length=64)
    model_name: str | None = Field(default=None, max_length=40)
    include_shap: bool = True

    @field_validator("waist", "hips", "bust", "bra_size", "height", "shoe_size_us", "size_num")
    @classmethod
    def ensure_finite(cls, v: float | None) -> float | None:
        return _check_finite(v)


class BrandCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chest: float | None = Field(default=None, gt=0, le=180)
    waist: float | None = Field(default=None, gt=0, le=160)
    hips: float | None = Field(default=None, gt=0, le=190)
    shoulder: float | None = Field(default=None, gt=0, le=65)
    height: float | None = Field(default=None, gt=0, le=220)
    unit: Literal["cm", "in"] = "cm"
    gender: Literal["women", "men"] = "women"
    category: str = Field(default="tops", max_length=32)
    preferred_fit: Literal["tight", "regular", "loose"] = "regular"
    preferred_brands: list[str] | None = Field(default=None, max_length=20)
    existing_brand: str | None = Field(default=None, max_length=64)
    existing_size: str | None = Field(default=None, max_length=24)

    @field_validator("chest", "waist", "hips", "shoulder", "height")
    @classmethod
    def ensure_finite(cls, v: float | None) -> float | None:
        return _check_finite(v)


class ReviewSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=2, max_length=300)
    top_k: int = Field(default=5, ge=1, le=25)
    method: Literal["auto", "faiss", "tfidf"] = "auto"
    item_id: str | None = Field(default=None, max_length=64)
    category: str | None = Field(default=None, max_length=64)


class FeedbackRequest(BaseModel):
    # extra="forbid" prevents accidental storage of personal body measurements, emails, or phone fields
    model_config = ConfigDict(extra="forbid")

    brand: str | None = Field(default=None, max_length=64)
    category: str | None = Field(default=None, max_length=64)
    recommended_size: str | None = Field(default=None, max_length=24)
    predicted_fit: Literal["small", "fit", "large"] | None = None
    actual_fit: Literal["small", "fit", "large"]
    comment: str = Field(default="", max_length=500)
    source: Literal["api", "streamlit", "cli", "test"] = "api"


def _require_feedback_admin(
    x_admin_token: str | None,
    authorization: str | None,
) -> None:
    expected = settings.feedback_admin_token.strip()
    if not expected:
        raise HTTPException(
            status_code=403,
            detail="Individual feedback retrieval is disabled; use GET /feedback/summary for aggregates.",
        )
    provided = x_admin_token
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if not verify_admin_token(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _load_clean_df() -> pd.DataFrame:
    pq = settings.data_processed_dir / "modcloth_clean.parquet"
    if not pq.exists():
        raise HTTPException(status_code=503, detail="Processed dataset not available yet.")
    return pd.read_parquet(pq, columns=["item_id", "user_id", "fit", "fit_label", "category_clean", "waist_in", "size_num"])


@app.get("/health")
def health() -> dict[str, Any]:
    db_status = feedback_store.health()
    return {
        "status": "ok",
        "model_artifacts_ready": predictor.loaded or predictor.load(),
        "review_index_ready": search_index.load() if search_index.metadata_df is None else True,
        "dataset_ready": (settings.data_processed_dir / "modcloth_clean.parquet").exists(),
        "size_charts_ready": (settings.size_charts_dir / "brands.json").exists(),
        "mongodb": db_status,
    }


@app.get("/ready")
def ready() -> dict[str, Any]:
    if not (
        (predictor.loaded or predictor.load())
        and (settings.size_charts_dir / "brands.json").is_file()
        and (settings.artifacts_dir / "category.joblib").is_file()
        and predictor.best_model_info["best_model"] in predictor.available_models()
    ):
        raise HTTPException(503, "Serving artifacts unavailable")
    return {
        "status": "ready",
        "models": predictor.available_models(),
        "best_model": predictor.best_model_info["best_model"],
        "categories": predictor.feature_schema["available_categories"],
        "cups": predictor.feature_schema["available_cup_sizes"],
    }


@app.post("/predict/fit")
def predict_fit(req: FitPredictionRequest) -> dict[str, Any]:
    if all(
        x is None
        for x in (req.waist, req.hips, req.bust, req.bra_size, req.height, req.shoe_size_us)
    ):
        raise HTTPException(422, detail="Supply body measurements")
    try:
        # Enforce sane range after unit conversion
        waist_in = to_inches(req.waist, req.unit)
        hips_in = to_inches(req.hips, req.unit)
        bust_in = to_inches(req.bust, req.unit)
        height_in = to_inches(req.height, req.unit)
        if waist_in is not None and not (18.0 <= waist_in <= 65.0):
            raise HTTPException(
                status_code=422,
                detail=f"Waist {waist_in:.1f} in is outside realistic bounds [18, 65].",
            )
        if hips_in is not None and not (26.0 <= hips_in <= 75.0):
            raise HTTPException(
                status_code=422,
                detail=f"Hips {hips_in:.1f} in is outside realistic bounds [26, 75].",
            )
        if bust_in is not None and not (24.0 <= bust_in <= 65.0):
            raise HTTPException(
                status_code=422,
                detail=f"Bust {bust_in:.1f} in is outside realistic bounds [24, 65].",
            )
        if height_in is not None and not (48.0 <= height_in <= 84.0):
            raise HTTPException(
                status_code=422,
                detail=f"Height {height_in:.1f} in is outside realistic bounds [48, 84].",
            )

        item_id = req.item_id.strip() if req.item_id and req.item_id.strip() else None
        result = predictor.predict(
            waist_in=waist_in,
            hips_in=hips_in,
            bust_in=bust_in,
            bra_size_num=req.bra_size,
            height_in=height_in,
            shoe_size_us=req.shoe_size_us,
            size_num=req.size_num,
            cup_size=req.cup_size,
            category=req.category,
            item_id=item_id,
            model_name=req.model_name,
            include_shap=req.include_shap,
        )
        # Attach historical ModCloth reviews ONLY for known ModCloth training products
        if result["known_product"] and item_id is not None:
            result["historical_reviews"] = _search_reviews(
                "tight loose fit size",
                top_k=3,
                item_id=item_id,
                category=req.category.strip().lower(),
                method="tfidf",
            )["results"]
            result["historical_reviews_scope"] = "modcloth_training_item_only"
        return result
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="Prediction unavailable.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid input or unavailable model.") from exc


@app.post("/recommend/cross-brand")
def recommend_cross_brand(req: BrandCompareRequest) -> dict[str, Any]:
    charts_path = settings.size_charts_dir / "brands.json"
    if not charts_path.exists():
        raise HTTPException(status_code=503, detail="Verified brand size charts file missing.")
    for key, low, high in [
        ("chest", 45, 180),
        ("waist", 45, 160),
        ("hips", 60, 190),
        ("shoulder", 30, 65),
        ("height", 120, 220),
    ]:
        value = getattr(req, key)
        if (
            value is not None
            and not low - 1e-6 <= value * (2.54 if req.unit == "in" else 1) <= high + 1e-6
        ):
            raise HTTPException(422, detail=f"Invalid {key} for {req.unit}")
    charts_data = load_size_charts(charts_path)
    return compare_across_brands(
        charts_data=charts_data,
        chest=req.chest,
        waist=req.waist,
        hips=req.hips,
        shoulder=req.shoulder,
        height=req.height,
        unit=req.unit,
        gender=req.gender,
        category=req.category,
        preferred_fit=req.preferred_fit,
        preferred_brands=req.preferred_brands,
        existing_brand=req.existing_brand,
        existing_size=req.existing_size,
    )


@app.get("/brands")
def list_brands() -> dict[str, Any]:
    charts_path = settings.size_charts_dir / "brands.json"
    if not charts_path.exists():
        raise HTTPException(status_code=503, detail="Verified brand size charts file missing.")
    return load_size_charts(charts_path)


def _search_reviews(*args, **kwargs) -> dict[str, Any]:
    result = search_index.search(*args, **kwargs)
    # Fail-closed: withhold raw ModCloth review text everywhere except explicit local/development mode
    # until dataset redistribution rights for free text are confirmed.
    if settings.app_env.strip().lower() not in {"development", "local"}:
        fields = {"item_id", "category", "size_num", "historical_fit_label", "similarity_score", "detected_aspects"}
        result["results"] = [
            {key: value for key, value in row.items() if key in fields}
            for row in result["results"]
        ]
    return result


@app.post("/reviews/search")
def search_reviews(req: ReviewSearchRequest) -> dict[str, Any]:
    return _search_reviews(
        query=req.query,
        top_k=req.top_k,
        method=req.method,
        item_id=req.item_id,
        category=req.category,
    )


@app.get("/reviews/aspects")
def review_aspects(sample_size: int = Query(default=5000, ge=100, le=50000)) -> dict[str, Any]:
    pq = settings.data_processed_dir / "modcloth_reviews.parquet"
    if not pq.exists():
        raise HTTPException(status_code=503, detail="Reviews dataset not available.")
    df = pd.read_parquet(pq, columns=["review_text_clean"])
    sub = df.sample(n=min(sample_size, len(df)), random_state=42)
    return {
        "sample_size": int(len(sub)),
        "aspect_counts": summarize_aspects(sub["review_text_clean"]),
    }


@app.get("/analytics/overview")
def analytics_overview() -> dict[str, Any]:
    df = _load_clean_df()
    return build_analytics_overview(df)


@app.get("/analytics/products")
def analytics_products(
    min_reviews: int = Query(default=20, ge=5, le=200),
    limit: int = Query(default=50, ge=5, le=200),
) -> dict[str, Any]:
    df = _load_clean_df()
    prod_df = compute_product_fit_summary(df, min_reviews=min_reviews).head(limit)
    return {"products": prod_df.to_dict(orient="records")}


@app.get("/metrics")
def model_metrics() -> dict[str, Any]:
    bench_path = settings.reports_dir / "model_benchmark.json"
    if not bench_path.exists():
        raise HTTPException(status_code=503, detail="Model benchmark report not generated yet.")
    return json.loads(bench_path.read_text(encoding="utf-8"))


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest) -> dict[str, Any]:
    try:
        return feedback_store.save_feedback(req.model_dump())
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="MongoDB unavailable, feedback not persisted") from exc


@app.get("/feedback/summary")
def feedback_summary() -> dict[str, Any]:
    """Public aggregate-only feedback counts (no individual rows, comments, or timestamps)."""
    try:
        summary = feedback_store.get_feedback_summary()
        # Brand names are arbitrary user input and may contain personal information.
        return {key: summary[key] for key in ("total_count", "actual_fit_counts")}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="MongoDB unavailable") from exc


@app.get("/feedback")
def get_feedback(
    limit: int = Query(default=20, ge=1, le=100),
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Admin-only retrieval of minimized feedback rows."""
    _require_feedback_admin(x_admin_token, authorization)
    try:
        return {"items": feedback_store.list_recent_feedback(limit=limit)}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="MongoDB unavailable") from exc
