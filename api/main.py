"""FastAPI backend for personalized fit prediction, cross-brand sizing, NLP search, and analytics."""

from __future__ import annotations

import json
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from fit_intel.analytics.ecommerce import build_analytics_overview, compute_product_fit_summary
from fit_intel.config import settings
from fit_intel.db.mongo import FeedbackStore
from fit_intel.models.predictor import FitPredictor
from fit_intel.nlp.review_search import ReviewSearchIndex, summarize_aspects
from fit_intel.recommender.cross_brand import compare_across_brands, load_size_charts, to_inches

app = FastAPI(
    title="Cross-Brand Clothing Fit Intelligence API",
    version="0.1.0",
    description="Personalized fit prediction, chart-based cross-brand size comparison, NLP/FAISS review retrieval, and analytics.",
)

predictor = FitPredictor(settings.artifacts_dir)
search_index = ReviewSearchIndex(settings.faiss_dir)
feedback_store = FeedbackStore(
    uri=settings.mongodb_uri,
    db_name=settings.mongodb_db_name,
    timeout_ms=settings.mongodb_server_selection_timeout_ms,
)


class FitPredictionRequest(BaseModel):
    waist: float | None = Field(default=None, ge=18, le=170)
    hips: float | None = Field(default=None, ge=25, le=200)
    bust: float | None = Field(default=None, ge=24, le=170)
    bra_size: float | None = Field(default=None, ge=26, le=56)
    height: float | None = Field(default=None, ge=48, le=220)
    shoe_size_us: float | None = Field(default=None, ge=3, le=16)
    size_num: float = Field(default=8.0, ge=0, le=50)
    unit: Literal["in", "cm"] = "in"
    cup_size: str = "unknown"
    category: str = "dresses"
    item_id: str | None = None
    model_name: str | None = None
    include_shap: bool = True


class BrandCompareRequest(BaseModel):
    chest: float | None = Field(default=None, gt=0, le=180)
    waist: float | None = Field(default=None, gt=0, le=160)
    hips: float | None = Field(default=None, gt=0, le=190)
    shoulder: float | None = Field(default=None, gt=0, le=65)
    height: float | None = Field(default=None, gt=0, le=220)
    unit: Literal["cm", "in"] = "cm"
    gender: Literal["women", "men"] = "women"
    category: str = "tops"
    preferred_fit: Literal["tight", "regular", "loose"] = "regular"
    preferred_brands: list[str] | None = None
    existing_brand: str | None = None
    existing_size: str | None = None


class ReviewSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=300)
    top_k: int = Field(default=5, ge=1, le=25)
    method: Literal["auto", "faiss", "tfidf"] = "auto"
    item_id: str | None = None
    category: str | None = None


class FeedbackRequest(BaseModel):
    brand: str | None = None
    category: str | None = None
    recommended_size: str | None = None
    predicted_fit: Literal["small", "fit", "large"] | None = None
    actual_fit: Literal["small", "fit", "large"]
    comment: str = Field(default="", max_length=1000)
    source: str = "api"


def _load_clean_df() -> pd.DataFrame:
    pq = settings.data_processed_dir / "modcloth_clean.parquet"
    if not pq.exists():
        raise HTTPException(status_code=503, detail="Processed dataset not available yet.")
    return pd.read_parquet(pq)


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
def ready():
    if not (
        (predictor.loaded or predictor.load())
        and (settings.size_charts_dir / "brands.json").is_file()
        and (settings.artifacts_dir / "category.joblib").is_file()
    ):
        raise HTTPException(503, "Serving artifacts unavailable")
    return {"status": "ready"}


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
            item_id=req.item_id,
            model_name=req.model_name,
            include_shap=req.include_shap,
        )
        if result["known_product"]:
            result["historical_reviews"] = search_index.search(
                "tight loose fit size",
                top_k=3,
                item_id=req.item_id.strip(),
                category=req.category.strip().lower(),
                method="tfidf",
            )["results"]
        return result
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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


@app.post("/reviews/search")
def search_reviews(req: ReviewSearchRequest) -> dict[str, Any]:
    return search_index.search(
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
    df = pd.read_parquet(pq)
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
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/feedback")
def get_feedback(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    try:
        return {"items": feedback_store.list_recent_feedback(limit=limit)}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
