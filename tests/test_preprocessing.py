"""Unit tests for leakage-free preprocessing and measurement normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fit_intel.data.preprocessing import (
    FORBIDDEN_FEATURE_COLS,
    MODEL_NUMERIC_COLS,
    normalize_cup_size,
    parse_height_to_inches,
    split_by_group,
    validate_and_clean_modcloth,
)


def test_parse_height_to_inches():
    assert parse_height_to_inches("5ft 6in") == pytest.approx(66.0)
    assert parse_height_to_inches("5' 4\"") == pytest.approx(64.0)
    assert parse_height_to_inches("5ft") == pytest.approx(60.0)
    assert np.isnan(parse_height_to_inches("invalid"))
    assert np.isnan(parse_height_to_inches("2ft 1in"))  # out of realistic range


def test_normalize_cup_size():
    assert normalize_cup_size("DD/E") == "dd/e"
    assert normalize_cup_size("dd") == "dd/e"
    assert normalize_cup_size("C") == "c"
    assert normalize_cup_size(None) == "unknown"


def test_validate_and_clean_removes_duplicates_and_bad_labels():
    raw = pd.DataFrame(
        [
            {"item_id": "1", "user_id": "u1", "fit": "fit", "size": 8, "waist": 28, "hips": 38, "bra size": 34, "height": "5ft 5in", "cup size": "b", "category": "dresses", "quality": 5, "review_text": "Great fit!"},
            {"item_id": "1", "user_id": "u1", "fit": "fit", "size": 8, "waist": 28, "hips": 38, "bra size": 34, "height": "5ft 5in", "cup size": "b", "category": "dresses", "quality": 5, "review_text": "Great fit!"},
            {"item_id": "2", "user_id": "u2", "fit": "small", "size": 4, "waist": 999, "hips": 34, "bra size": 32, "height": "5ft 2in", "cup size": "a", "category": "tops", "quality": 3, "review_text": "Too tight"},
            {"item_id": "3", "user_id": "u3", "fit": "unknown_label", "size": 10, "waist": 30, "hips": 40, "bra size": 36, "height": "5ft 7in", "cup size": "c", "category": "tops", "quality": 4, "review_text": "Bad label"},
        ]
    )
    clean, rep = validate_and_clean_modcloth(raw)
    assert rep["duplicates_removed"] == 1
    assert rep["dropped_invalid_fit"] == 1
    assert len(clean) == 2
    # Outlier waist=999 flagged to NaN
    assert np.isnan(clean.loc[clean["item_id"] == "2", "waist_in"].iloc[0])
    # Forbidden post-purchase features must NOT be in MODEL_NUMERIC_COLS
    assert FORBIDDEN_FEATURE_COLS.isdisjoint(set(MODEL_NUMERIC_COLS))


def test_split_by_group_prevents_user_leakage():
    df = pd.DataFrame(
        {
            "user_id": [f"u{i // 2}" for i in range(60)],
            "item_id": [f"item{i % 10}" for i in range(60)],
            "fit": ["fit"] * 60,
        }
    )
    out = split_by_group(df, group_col="user_id", train_ratio=0.7, val_ratio=0.15, seed=42)
    train_u = set(out.loc[out["split"] == "train", "user_id"])
    val_u = set(out.loc[out["split"] == "val", "user_id"])
    test_u = set(out.loc[out["split"] == "test", "user_id"])
    assert train_u.isdisjoint(val_u)
    assert train_u.isdisjoint(test_u)
    assert val_u.isdisjoint(test_u)
