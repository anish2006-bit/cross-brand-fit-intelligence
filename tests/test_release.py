import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app, predictor
from fit_intel.models.predictor import FitPredictor
from fit_intel.nlp.review_search import ReviewSearchIndex

client = TestClient(app)


def test_units():
    def sizes(unit, chest):
        r = client.post("/recommend/cross-brand", json=dict(chest=chest, unit=unit))
        assert r.status_code == 200
        return [v["recommended_size"] for v in r.json()["recommendations"]]

    assert sizes("in", 36) == sizes("cm", 91.44)
    assert (
        client.post("/recommend/cross-brand", json={"unit": "in", "chest": 100}).status_code == 422
    )


def test_missing_and_unsafe(tmp_path):
    with pytest.raises(RuntimeError):
        FitPredictor(tmp_path).predict(waist_in=30)
    assert client.post("/predict/fit", json={}).status_code == 422
    if predictor.load():
        with pytest.raises(ValueError):
            predictor.predict(model_name="../preprocessor", waist_in=30)


def test_train_reviews_only(tmp_path):
    idx = ReviewSearchIndex(tmp_path)
    row = dict(
        item_id="a",
        category_clean="tops",
        review_text_clean="tight sleeves and waist",
        split="test",
    )
    with pytest.raises(ValueError):
        idx.build(pd.DataFrame([row]), use_sentence_transformers=False)
    idx.build(pd.DataFrame([dict(row, split="train")]), use_sentence_transformers=False)
    idx = ReviewSearchIndex(tmp_path)
    assert not idx.search("tight", item_id="b")["results"]
    assert not idx.search("zzzz")["results"]
    assert idx.search("tight", method="faiss")["method_used"] == "tfidf_cosine"


def test_model_roundtrip():
    if not (predictor.artifacts_dir / "category.joblib").exists():
        pytest.skip("Run bootstrap first")
    a = predictor.predict(waist_in=25, hips_in=34)
    b = predictor.predict(waist_in=40, hips_in=49, category="unlisted")
    assert a["model_used"] == "category" and a["class_probabilities"] != b["class_probabilities"]
    assert any("Unknown category" in w for w in b["warnings"])
    item = str(predictor.item_stats.item_id.iloc[0])
    tree = predictor.predict(waist_in=28, item_id=item, model_name="xgboost")
    assert tree["known_product"] and tree["local_shap_top_features"]
    assert (
        tree["class_probabilities"]
        == FitPredictor(predictor.artifacts_dir).predict(
            waist_in=28, item_id=item, model_name="xgboost", include_shap=False
        )["class_probabilities"]
    )
