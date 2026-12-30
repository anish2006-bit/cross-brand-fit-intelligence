"""Unit tests for adapted PyTorch SFNet architecture, NLP search, and FastAPI endpoints."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from fit_intel.nlp.review_search import ReviewSearchIndex, clean_review_text, extract_fit_aspects


def test_sfnet_forward_and_unknown_cold_start():
    torch=pytest.importorskip("torch")
    from fit_intel.models.size_fit_net import SFNet
    cfg = {
        "embedding_dim": 8,
        "num_user_emb": 10,
        "num_cup_size_emb": 5,
        "num_item_emb": 10,
        "num_category_emb": 4,
        "num_user_numeric": 4,
        "num_item_numeric": 3,
        "user_pathway": [16, 8],
        "item_pathway": [16, 8],
        "combined_pathway": [16, 8],
        "activation": "relu",
        "dropout": 0.1,
        "use_layer_norm": True,
        "num_targets": 3,
    }
    model = SFNet(cfg)
    model.eval()
    batch = {
        "user_id": torch.tensor([0, 3], dtype=torch.long),  # 0 = unseen customer <UNK>
        "cup_size": torch.tensor([0, 2], dtype=torch.long),
        "user_numeric": torch.randn(2, 4),
        "item_id": torch.tensor([0, 5], dtype=torch.long),  # 0 = unseen product <UNK>
        "category": torch.tensor([1, 2], dtype=torch.long),
        "item_numeric": torch.randn(2, 3),
    }
    logits, probs = model(batch)
    assert logits.shape == (2, 3)
    assert probs.shape == (2, 3)
    assert np.allclose(probs.detach().numpy().sum(axis=1), 1.0, atol=1e-5)


def test_nlp_clean_aspects_and_tfidf_search(tmp_path):
    txt = "Runs super tight in the bust and waist, fabric has no stretch! https://example.com"
    cleaned = clean_review_text(txt)
    assert "http" not in cleaned
    aspects = extract_fit_aspects(txt)
    assert "tightness" in aspects
    assert "fabric" in aspects

    df = pd.DataFrame(
        [
            {"item_id": "10", "category_clean": "dresses", "size_num": 8, "fit": "small", "split": "train", "review_text_clean": "Way too tight across the chest and bust, had to size up."},
            {"item_id": "20", "category_clean": "tops", "size_num": 10, "fit": "large", "split": "train", "review_text_clean": "Very roomy and baggy around the waist, runs large."},
            {"item_id": "30", "category_clean": "dresses", "size_num": 8, "fit": "fit", "split": "train", "review_text_clean": "Soft comfortable fabric and true to size fit!"},
            {"item_id": "40", "category_clean": "dresses", "size_num": 8, "fit": "small", "split": "test", "review_text_clean": "Should never leak test review into train index!"},
        ]
    )
    idx = ReviewSearchIndex(tmp_path / "faiss")
    rep = idx.build(df, max_reviews=100, use_sentence_transformers=False)
    assert rep["num_reviews_indexed"] == 3  # test review excluded!
    res = idx.search("tight bust chest", top_k=2, method="tfidf")
    assert res["method_used"] == "tfidf_cosine"
    assert res["results"][0]["item_id"] == "10"


def test_api_health_and_cross_brand():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["size_charts_ready"] is True

    r2 = client.post(
        "/recommend/cross-brand",
        json={
            "chest": 92,
            "waist": 74,
            "hips": 99,
            "unit": "cm",
            "gender": "women",
            "category": "tops",
            "preferred_fit": "regular",
        },
    )
    assert r2.status_code == 200
    data = r2.json()
    assert len(data["recommendations"]) >= 2

    # Invalid negative unit value rejected by Pydantic validation
    r3 = client.post("/predict/fit", json={"waist": -5, "unit": "in"})
    assert r3.status_code == 422


def test_api_prediction_when_artifacts_ready():
    client = TestClient(app)
    health = client.get("/health").json()
    if not health["model_artifacts_ready"]:
        pytest.skip("No model artifacts")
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
        },
    )
    assert r.status_code == 200
    pred = r.json()
    assert pred["predicted_fit"] in {"small", "fit", "large"}
    assert sum(pred["class_probabilities"].values()) == pytest.approx(1.0, abs=0.02)
