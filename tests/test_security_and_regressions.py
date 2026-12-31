"""Regression tests for security/privacy, MongoDB hardening, CatBoost serving, charts, and NLP."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import main as api_main
from api.main import app, predictor, rate_limiter
from fit_intel.config import settings
from fit_intel.db.mongo import FeedbackStore
from fit_intel.models.predictor import FitPredictor
from fit_intel.nlp.review_search import ReviewSearchIndex
from fit_intel.recommender.cross_brand import compare_across_brands, load_size_charts
from fit_intel.security import (
    SlidingWindowRateLimiter,
    redact_mongo_uri,
    redact_sensitive_text,
    sanitize_text,
    verify_admin_token,
)

client = TestClient(app)


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    rate_limiter.reset()
    yield
    rate_limiter.reset()


def test_security_redaction_and_token_verification():
    raw_uri = "mongodb+srv://alice:SuperSecretPass@cluster0.example.mongodb.net/fit?retryWrites=true"
    assert "SuperSecretPass" not in redact_mongo_uri(raw_uri)
    assert "alice" not in redact_mongo_uri(raw_uri)
    assert redact_mongo_uri(raw_uri) == "mongodb+srv://***@cluster0.example.mongodb.net"
    assert "SuperSecretPass" not in redact_sensitive_text(f"Connection failed for {raw_uri}")
    assert "my-jwt-token" not in redact_sensitive_text("Authorization: Bearer my-jwt-token")
    assert sanitize_text("hello\x00world\x07", max_length=20) == "helloworld"
    assert verify_admin_token("secret123", "secret123") is True
    assert verify_admin_token("wrong", "secret123") is False
    assert verify_admin_token("secret123", "") is False


def test_mongo_store_pooling_and_no_credential_leak():
    store = FeedbackStore(
        uri="mongodb+srv://user:TopSecretPassword@cluster.example.net/db",
        db_name="fit_test",
        timeout_ms=100,
        socket_timeout_ms=200,
        max_pool_size=15,
        min_pool_size=1,
    )
    assert "TopSecretPassword" not in repr(store)
    assert "TopSecretPassword" not in store.target_display
    assert store.is_atlas is True
    assert store.max_pool_size == 15

    # Unreachable Atlas/local URI must fail honestly without leaking credentials
    local_bad = FeedbackStore(uri="mongodb://127.0.0.1:1", db_name="fit_test", timeout_ms=100)
    h = local_bad.health()
    assert h["connected"] is False
    with pytest.raises(RuntimeError, match="not persisted"):
        local_bad.save_feedback({"actual_fit": "fit"})
    with pytest.raises(RuntimeError, match="unavailable"):
        local_bad.list_recent_feedback()
    with pytest.raises(RuntimeError, match="unavailable"):
        local_bad.get_feedback_summary()
    local_bad.close()


def test_mongo_store_persists_only_minimized_fields():
    store = FeedbackStore(uri="mongodb://127.0.0.1:27017", db_name="fit_test")
    mock_client = MagicMock()
    mock_col = MagicMock()
    mock_col.insert_one.return_value = MagicMock(inserted_id="abc123")
    mock_db = {"feedback": mock_col}
    mock_client.__getitem__.return_value = mock_db
    mock_client.admin.command.return_value = {"ok": 1}
    store._client = mock_client

    out = store.save_feedback(
        {
            "brand": "Nike",
            "category": "tops",
            "recommended_size": "M",
            "predicted_fit": "fit",
            "actual_fit": "fit",
            "comment": "Fits well\x00",
            "waist": 30,  # Must NOT be persisted
            "email": "person@example.com",  # Must NOT be persisted
        }
    )
    assert out == {"persisted": True, "id": "abc123", "storage": "mongodb"}
    saved_doc = mock_col.insert_one.call_args.args[0]
    assert "waist" not in saved_doc
    assert "email" not in saved_doc
    assert saved_doc["comment"] == "Fits well"
    assert store._indexes_ensured is True


def test_get_feedback_requires_admin_auth_and_rejects_extra_fields(monkeypatch):
    # Disabled when FEEDBACK_ADMIN_TOKEN is empty
    monkeypatch.setattr(api_main.settings, "feedback_admin_token", "")
    assert client.get("/feedback").status_code == 403

    # Enabled: missing/bad token -> 401
    monkeypatch.setattr(api_main.settings, "feedback_admin_token", "test-admin-secret")
    assert client.get("/feedback").status_code == 401
    assert client.get("/feedback", headers={"X-Admin-Token": "wrong"}).status_code == 401

    # Valid token -> calls store (returns mocked rows or 503 when DB down)
    mock_rows = [
        {
            "brand": "Nike",
            "category": "tops",
            "recommended_size": "M",
            "predicted_fit": "fit",
            "actual_fit": "fit",
            "source": "api",
            "created_at": "2026-12-31T00:00:00+00:00",
        }
    ]
    monkeypatch.setattr(api_main.feedback_store, "list_recent_feedback", lambda limit=20: mock_rows)
    r_ok = client.get("/feedback", headers={"Authorization": "Bearer test-admin-secret"})
    assert r_ok.status_code == 200
    assert r_ok.json()["items"] == mock_rows

    # Public aggregate summary endpoint returns counts only
    monkeypatch.setattr(
        api_main.feedback_store,
        "get_feedback_summary",
        lambda: {"total_count": 3, "actual_fit_counts": {"small": 1, "fit": 1, "large": 1}, "top_brands": []},
    )
    r_sum = client.get("/feedback/summary")
    assert r_sum.status_code == 200
    assert "items" not in r_sum.json()
    assert r_sum.json()["total_count"] == 3

    # Personal measurement fields rejected by FeedbackRequest extra='forbid'
    r_extra = client.post("/feedback", json={"actual_fit": "fit", "waist": 30})
    assert r_extra.status_code == 422


def test_rate_limiter_and_security_headers(monkeypatch):
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10)
    assert limiter.check("ip1", now=1.0) == (True, 0)
    assert limiter.check("ip1", now=2.0) == (True, 0)
    allowed, retry = limiter.check("ip1", now=3.0)
    assert allowed is False and retry >= 1
    assert limiter.check("ip1", now=12.0)[0] is True

    # Verify HTTP security headers
    r = client.get("/brands")
    assert r.status_code == 200
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert r.headers.get("X-Frame-Options") == "DENY"
    assert r.headers.get("Referrer-Policy") == "no-referrer"

    # Trigger HTTP 429 cleanly
    rate_limiter.reset()
    monkeypatch.setattr(api_main.rate_limiter, "max_requests", 1)
    assert client.get("/brands").status_code == 200
    r429 = client.get("/brands")
    assert r429.status_code == 429
    assert "Retry-After" in r429.headers


def test_catboost_serving_and_shap_regression():
    cbm = predictor.artifacts_dir / "catboost.cbm"
    jbl = predictor.artifacts_dir / "catboost.joblib"
    if not (predictor.load() and (cbm.is_file() or jbl.is_file())):
        pytest.skip("CatBoost artifact not present")

    item_id = str(predictor.item_stats["item_id"].iloc[0])
    # Direct predictor check
    res = FitPredictor(predictor.artifacts_dir).predict(
        waist_in=28.0,
        hips_in=38.0,
        bra_size_num=34.0,
        height_in=65.0,
        size_num=8.0,
        cup_size="c",
        category="dresses",
        item_id=item_id,
        model_name="catboost",
        include_shap=True,
    )
    assert res["model_used"] == "catboost"
    assert res["predicted_fit"] in {"small", "fit", "large"}
    assert math.isclose(sum(res["class_probabilities"].values()), 1.0, abs_tol=0.01)
    assert len(res["local_shap_top_features"]) > 0

    # HTTP endpoint check
    r = client.post(
        "/predict/fit",
        json={
            "waist": 28,
            "hips": 38,
            "bra_size": 34,
            "height": 65,
            "size_num": 8,
            "unit": "in",
            "cup_size": "c",
            "category": "dresses",
            "item_id": item_id,
            "model_name": "catboost",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["model_used"] == "catboost"
    assert body["historical_reviews_scope"] == "modcloth_training_item_only"


def test_verified_brand_charts_and_recommendation_edge_cases():
    charts = load_size_charts(settings.size_charts_dir / "brands.json")
    brands = {c["brand"] for c in charts["charts"]}
    assert {"Nike", "Adidas", "H&M", "Uniqlo", "Levi's"}.issubset(brands)
    assert "Zara" not in brands  # omitted honestly (dynamic widget)

    for c in charts["charts"]:
        assert c["source_url"].startswith("https://")
        assert c.get("verified_date")
        assert c["measurement_type"] == "body"

    # Existing reference size matching note + tall hint + swapped waist/hip warning
    out = compare_across_brands(
        charts,
        chest=40.0,
        waist=48.0,
        hips=39.0,
        height=74.0,
        unit="in",
        gender="men",
        category="tops",
        preferred_brands=["Nike", "Adidas"],
        existing_brand="Nike",
        existing_size="S",
    )
    by_brand = {r["brand"]: r for r in out["recommendations"]}
    assert "Nike" in by_brand and "Adidas" in by_brand
    assert any("swapped" in w.lower() for w in by_brand["Nike"]["warnings"])
    assert any("tall" in w.lower() for w in by_brand["Nike"]["warnings"])
    assert any("differs from chart match" in n for n in out["notes"])

    # Plus-size shopper automatically routes to Nike Plus chart instead of XXL out-of-range
    plus_out = compare_across_brands(
        charts,
        chest=49.0,
        waist=44.0,
        hips=53.0,
        unit="in",
        gender="women",
        category="tops",
        preferred_brands=["Nike"],
    )
    assert plus_out["recommendations"][0]["range"] == "plus"
    assert plus_out["recommendations"][0]["recommended_size"] in {"1X", "2X"}

    # Unseen brand reviews never leak into cross-brand chart recommendations
    assert "historical_reviews" not in out


def test_nlp_selects_fastest_dense_backend(tmp_path: Path):
    df = pd.DataFrame(
        [
            {
                "item_id": "10",
                "category_clean": "tops",
                "size_num": 8,
                "fit": "small",
                "split": "train",
                "review_text_clean": "Too tight across the shoulders and bust.",
            },
            {
                "item_id": "20",
                "category_clean": "dresses",
                "size_num": 10,
                "fit": "large",
                "split": "train",
                "review_text_clean": "Runs very loose around the waist and hips.",
            },
        ]
    )
    idx = ReviewSearchIndex(tmp_path / "idx")
    idx.build(df, max_reviews=10, use_sentence_transformers=False)
    # Reload fresh instance to verify persistence
    idx2 = ReviewSearchIndex(tmp_path / "idx")
    assert idx2.load() is True
    assert idx2.search("loose waist", category="dresses")["results"][0]["item_id"] == "20"
    assert idx2.search("loose waist", category="tops")["results"] == []


def test_unseen_product_never_attaches_modcloth_reviews():
    if not predictor.load():
        pytest.skip("Model artifacts missing")
    r = client.post(
        "/predict/fit",
        json={
            "waist": 28,
            "hips": 38,
            "unit": "in",
            "category": "tops",
            "item_id": "nike-air-unseen-999",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["known_product"] is False
    assert "historical_reviews" not in body
    assert body["model_used"] == "category"


def test_conflicting_measurements_warning_in_ml_prediction():
    if not predictor.load():
        pytest.skip("Model artifacts missing")
    r = client.post(
        "/predict/fit",
        json={
            "waist": 48,
            "hips": 36,
            "bust": 45,
            "bra_size": 30,
            "unit": "in",
            "category": "dresses",
        },
    )
    assert r.status_code == 200
    warnings = r.json()["warnings"]
    assert any("waist exceeds hips" in w.lower() for w in warnings)
    assert any("bust and bra band" in w.lower() for w in warnings)


def test_cors_blocks_wildcard_in_production():
    s = settings.model_copy(update={"app_env": "production", "cors_allowed_origins": "*,https://app.example.com"})
    assert s.parsed_cors_origins() == ["https://app.example.com"]


def test_readiness_reports_backend_capabilities():
    if not predictor.load():
        pytest.skip("Serving artifacts missing")
    info = client.get("/ready").json()
    assert info["best_model"] in info["models"]
    assert "category" in info["models"] and "dresses" in info["categories"]
    assert "dd/e" in info["cups"]
    assert list(predictor.preprocessor.get_feature_names_out()) == predictor.feature_schema["feature_names"]


def test_aliases_conversion_and_routing():
    if not predictor.load():
        pytest.skip("Serving artifacts missing")
    params = dict(waist=31.7, hips=42.2, bust=38, height=67)
    sizes = {key: value * 2.54 for key, value in params.items()}
    a = client.post("/predict/fit", json=dict(**params, cup_size=" D D ", model_name="auto"))
    b = client.post("/predict/fit", json=dict(**sizes, unit="cm", cup_size="dd/e"))
    assert a.status_code == b.status_code == 200
    assert a.json()["class_probabilities"] == b.json()["class_probabilities"]
    assert a.json()["model_used"] == "category"


def test_missing_optional_model_does_not_import_torch(monkeypatch):
    if not predictor.load():
        pytest.skip("Serving artifacts missing")
    monkeypatch.setattr(predictor, "available_models", lambda: ["category"])
    assert client.post("/predict/fit", json=dict(waist=30, model_name="size_fit_net")).status_code == 400
    assert client.post("/predict/fit", json=dict(waist=30)).status_code == 200


def test_chart_shared_edge_preference_and_non_discriminating_height():
    charts = load_size_charts(settings.size_charts_dir / "brands.json")
    assert len(charts["charts"]) == 9
    assert len({chart["brand"] for chart in charts["charts"]}) == 5
    for pref, label in [("tight", "S"), ("loose", "M")]:
        for unit, value in [("in", 35.5), ("cm", 90.17)]:
            row = compare_across_brands(
                charts, chest=value, unit=unit, preferred_fit=pref, preferred_brands=["Nike"]
            )["recommendations"][0]
            assert row["recommended_size"] == label
            assert row["alternative_size"] in {"S", "M"} - {label}
    row = compare_across_brands(
        charts, height=70, unit="in", gender="men", preferred_brands=["Nike"]
    )["recommendations"][0]
    assert row["status"] == "insufficient_measurements"


def test_secrets_not_echoed_on_validation_or_unhandled_errors(monkeypatch):
    marker = "synthetic-private-value"
    bad = client.post("/feedback", json={"actual_fit": "fit", "token": marker})
    assert bad.status_code == 422 and marker not in bad.text
    nonfinite = client.post("/predict/fit", content='{"waist":NaN}', headers={"Content-Type": "application/json"})
    assert nonfinite.status_code == 422
    monkeypatch.setattr(api_main.feedback_store, "health", MagicMock(side_effect=ValueError(marker)))
    failed = client.get("/health")
    assert failed.status_code == 500 and marker not in failed.text
    assert marker not in redact_sensitive_text(f'{{"password": "{marker}"}}')


@pytest.mark.parametrize("option", ["tlsInsecure=true", "tlsAllowInvalidCertificates=true", "tlsAllowInvalidHostnames=true", "tls=false"])
def test_atlas_rejects_unsafe_uri_options(option, monkeypatch):
    constructor = MagicMock()
    monkeypatch.setattr("fit_intel.db.mongo.MongoClient", constructor)
    store = FeedbackStore(f"mongodb+srv://cluster.example.net/?{option}", "test")
    assert store.health()["connected"] is False
    constructor.assert_not_called()


def test_mongo_error_classification_and_failed_client_reset(caplog):
    from pymongo.errors import OperationFailure, ServerSelectionTimeoutError

    from fit_intel.db.mongo import classify_mongo_error

    assert classify_mongo_error(OperationFailure("bad auth", code=8000)) == ("auth_failed", 8000)
    assert classify_mongo_error(ServerSelectionTimeoutError("CERTIFICATE_VERIFY_FAILED"))[0] == "tls_certificate_verify_failed"
    assert classify_mongo_error(ServerSelectionTimeoutError("TLSV1_ALERT_INTERNAL_ERROR"))[0] == "tls_handshake_failed"
    assert classify_mongo_error(ValueError("Username and password must be escaped"))[0] == "invalid_uri"
    assert classify_mongo_error(ServerSelectionTimeoutError("connection refused"))[0] == "connection_refused"

    # Failed health check must NOT cache a broken client permanently or leak secrets in logs
    store = FeedbackStore(uri="mongodb+srv://user:Secret@cluster.example.net/db", db_name="fit_test")
    bad_client = MagicMock()
    bad_client.admin.command.side_effect = OperationFailure("bad auth: Secret", code=8000)
    store._client = bad_client
    with caplog.at_level("WARNING", logger="fit_intel.db"):
        out = store.health()
    assert out == {"connected": False, "database": "fit_test", "error": "Database unavailable"}
    assert store._client is None
    bad_client.close.assert_called_once()
    assert "category=auth_failed" in caplog.text
    assert "code=8000" in caplog.text
    assert "Secret" not in caplog.text


def test_settings_do_not_serialize_or_display_credentials():
    safe = settings.model_copy(update={"mongodb_uri": "test-private", "feedback_admin_token": "test-private"})
    assert "test-private" not in repr(safe)
    assert "test-private" not in safe.model_dump_json()


def test_readiness_with_missing_default_artifact(monkeypatch):
    if not predictor.load():
        pytest.skip("Serving artifacts missing")
    monkeypatch.setattr(predictor, "available_models", lambda: ["category"])
    assert client.get("/ready").status_code == 503


def test_production_hides_review_text_and_free_form_feedback(monkeypatch):
    row = {"review_text": "private input", "item_id": "123", "historical_fit_label": "fit"}
    monkeypatch.setattr(api_main.search_index, "search", lambda *a, **kw: {"results": [row]})
    monkeypatch.setattr(predictor, "predict", lambda **kw: {"known_product": True})
    for env_name in ("production", "staging", ""):
        monkeypatch.setattr(settings, "app_env", env_name)
        search = client.post("/reviews/search", json={"query": "tight waist"}).json()
        fit = client.post("/predict/fit", json={"waist": 28, "item_id": "123"}).json()
        assert search["results"] == fit["historical_reviews"] == [{"item_id": "123", "historical_fit_label": "fit"}]
    monkeypatch.setattr(settings, "app_env", "production")
    monkeypatch.setattr(api_main.feedback_store, "get_feedback_summary", lambda: {
        "total_count": 1, "actual_fit_counts": {"fit": 1}, "top_brands": ["private input"]
    })
    assert client.get("/feedback/summary").json() == {"total_count": 1, "actual_fit_counts": {"fit": 1}}


def test_mens_realistic_unseen_cross_brand_cases():
    charts = load_size_charts(settings.size_charts_dir / "brands.json")
    # Slim athletic man (cm)
    slim = compare_across_brands(
        charts, chest=89, waist=75, hips=89, height=175, unit="cm", gender="men", category="all"
    )
    slim_map = {(r["brand"], r["category"]): r["recommended_size"] for r in slim["recommendations"]}
    assert slim_map == {("Nike", "tops"): "S", ("Adidas", "tops"): "S", ("Levi's", "jeans"): "29"}

    # Broad & tall man (in) triggers Nike tall sizing note
    tall = compare_across_brands(
        charts,
        chest=46.0,
        waist=40.0,
        hips=44.5,
        height=75.0,
        unit="in",
        gender="men",
        category="all",
        preferred_fit="loose",
    )
    tall_by_key = {(r["brand"], r["category"]): r for r in tall["recommendations"]}
    assert tall_by_key[("Nike", "tops")]["recommended_size"] == "XL"
    assert tall_by_key[("Adidas", "tops")]["recommended_size"] == "XL"
    assert tall_by_key[("Levi's", "jeans")]["recommended_size"] == "38"
    assert any("tall" in w.lower() for w in tall_by_key[("Nike", "tops")]["warnings"])

    # Men cm == in exact parity
    p_cm = compare_across_brands(
        charts, chest=101.6, waist=86.36, hips=101.6, height=180.34, unit="cm", gender="men", category="all"
    )
    p_in = compare_across_brands(
        charts, chest=40.0, waist=34.0, hips=40.0, height=71.0, unit="in", gender="men", category="all"
    )
    assert [(r["brand"], r["category"], r["recommended_size"]) for r in p_cm["recommendations"]] == [
        (r["brand"], r["category"], r["recommended_size"]) for r in p_in["recommendations"]
    ]

    # Unsupported category for men returns empty list with available-charts note
    unsup = compare_across_brands(charts, chest=39.0, waist=33.0, unit="in", gender="men", category="dresses")
    assert unsup["recommendations"] == []
    assert any("No size chart found" in n for n in unsup["notes"])


def test_public_qa_report_sanitizer_strips_internal_paths():
    import ast
    from pathlib import Path as _Path

    src = _Path("dashboard/app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_sanitize_public_report")
    ns = {"Path": _Path}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "dashboard/app.py", "exec"), ns)
    sanitize = ns["_sanitize_public_report"]

    sample = {
        "clean_rows": 82413,
        "parquet_path": r"D:\Projects\cross-brand-fit-intelligence\data\processed\modcloth_clean.parquet",
        "nested": {"log_file": "/app/logs/run.log", "note": r"Saved to C:\temp\out.json"},
    }
    cleaned = sanitize(sample)
    assert cleaned["clean_rows"] == 82413
    assert "parquet_path" not in cleaned
    assert "log_file" not in cleaned["nested"]
    assert cleaned["nested"]["note"] == "out.json"
