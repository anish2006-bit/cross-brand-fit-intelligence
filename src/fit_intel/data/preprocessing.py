"""Leakage-free loading, validation, cleaning, and splitting for clothing fit datasets."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

LABEL_MAP = {"small": 0, "fit": 1, "large": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

# Post-purchase columns that MUST NEVER enter model features
FORBIDDEN_FEATURE_COLS = {
    "fit",
    "fit_label",
    "review_text",
    "review_summary",
    "quality",
    "length",
    "length_clean",
    "rating",
    "user_name",
    "review_date",
    "split",
    "is_duplicate",
}

MODEL_NUMERIC_COLS = ["waist_in", "hips_in", "bust_in", "bra_size_num", "height_in", "shoe_size_us", "size_num"]
MODEL_CATEGORICAL_COLS = ["cup_size_clean", "category_clean"]


def parse_height_to_inches(val: Any) -> float:
    """Convert ModCloth/RTR height strings like \"5ft 6in\" or \"5' 6\\\"\" to inches."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip().lower()
    if not s:
        return np.nan
    # Pattern: 5ft 6in or 5' 6" or 5'6"
    m = re.match(r"^\s*(\d+)\s*(?:ft|')\s*(\d+(?:\.\d+)?)?\s*(?:in|\")?\s*$", s)
    if m:
        ft = float(m.group(1))
        inch = float(m.group(2)) if m.group(2) else 0.0
        total = ft * 12.0 + inch
        return total if 48.0 <= total <= 84.0 else np.nan
    try:
        num = float(s)
        return num if 48.0 <= num <= 84.0 else np.nan
    except ValueError:
        return np.nan


def parse_numeric(val: Any, min_val: float | None = None, max_val: float | None = None) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    try:
        num = float(val)
    except (ValueError, TypeError):
        return np.nan
    if min_val is not None and num < min_val:
        return np.nan
    if max_val is not None and num > max_val:
        return np.nan
    return num


def normalize_cup_size(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "unknown"
    s = str(val).strip().lower().replace(" ", "")
    if not s:
        return "unknown"
    valid = {
        "aa", "a", "b", "c", "d", "dd/e", "ddd/f", "dddd/g",
        "h", "i", "j", "k", "d/dd", "dd", "ddd", "e", "f", "g",
    }
    if s in {"dd", "e", "d/dd"}:
        return "dd/e"
    if s in {"ddd", "f"}:
        return "ddd/f"
    if s in {"g", "dddd/g"}:
        return "dddd/g"
    return s if s in valid else "other"


def normalize_category(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "unknown"
    s = str(val).strip().lower()
    return s if s else "unknown"


def load_modcloth_raw(gz_path: Path) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return pd.DataFrame(records)


def load_rtr_raw(gz_path: Path, max_rows: int | None = None) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_rows is not None and i >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return pd.DataFrame(records)


def validate_and_clean_modcloth(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate schema, clean measurements, detect duplicates, and flag outliers."""
    required_cols = {"item_id", "user_id", "fit", "size"}
    missing_req = required_cols - set(df_raw.columns)
    if missing_req:
        raise ValueError(f"ModCloth raw schema missing required columns: {sorted(missing_req)}")

    report: dict[str, Any] = {
        "raw_rows": int(len(df_raw)),
        "raw_columns": sorted(df_raw.columns.tolist()),
        "missing_before": {c: int(df_raw[c].isna().sum()) for c in df_raw.columns},
    }

    df = df_raw.copy()

    # Standardize target labels
    df["fit"] = df["fit"].astype(str).str.strip().str.lower()
    valid_fit_mask = df["fit"].isin(LABEL_MAP.keys())
    report["dropped_invalid_fit"] = int((~valid_fit_mask).sum())
    df = df.loc[valid_fit_mask].copy()
    df["fit_label"] = df["fit"].map(LABEL_MAP).astype(int)

    # Identifiers as strings
    df["item_id"] = df["item_id"].astype(str).str.strip()
    df["user_id"] = df["user_id"].astype(str).str.strip()
    missing_ids = (df["item_id"] == "") | (df["user_id"] == "") | (df["item_id"] == "nan") | (df["user_id"] == "nan")
    report["dropped_missing_ids"] = int(missing_ids.sum())
    df = df.loc[~missing_ids].copy()

    # Detect exact duplicates (excluding blank review text noise)
    dup_subset = [c for c in ["item_id", "user_id", "size", "fit", "review_text", "review_summary"] if c in df.columns]
    dup_mask = df.duplicated(subset=dup_subset, keep="first")
    report["duplicates_removed"] = int(dup_mask.sum())
    df = df.loc[~dup_mask].copy()

    # Numeric measurement normalization with physiological sanity bounds (flags outliers -> NaN)
    df["waist_in"] = df["waist"].apply(lambda v: parse_numeric(v, 18.0, 65.0)) if "waist" in df.columns else np.nan
    df["hips_in"] = df["hips"].apply(lambda v: parse_numeric(v, 26.0, 75.0)) if "hips" in df.columns else np.nan
    df["bust_in"] = df["bust"].apply(lambda v: parse_numeric(v, 24.0, 65.0)) if "bust" in df.columns else np.nan
    df["bra_size_num"] = df["bra size"].apply(lambda v: parse_numeric(v, 26.0, 56.0)) if "bra size" in df.columns else np.nan
    df["height_in"] = df["height"].apply(parse_height_to_inches) if "height" in df.columns else np.nan
    df["shoe_size_us"] = df["shoe size"].apply(lambda v: parse_numeric(v, 3.0, 16.0)) if "shoe size" in df.columns else np.nan
    df["size_num"] = df["size"].apply(lambda v: parse_numeric(v, 0.0, 50.0))

    # Categorical cleaning
    df["cup_size_clean"] = df["cup size"].apply(normalize_cup_size) if "cup size" in df.columns else "unknown"
    df["category_clean"] = df["category"].apply(normalize_category) if "category" in df.columns else "unknown"
    df["length_clean"] = df["length"].apply(normalize_category) if "length" in df.columns else "unknown"

    # Keep review, length, & quality columns strictly for NLP / Analytics (NEVER model predictors!)
    df["review_text_clean"] = df["review_text"].fillna("").astype(str).str.strip() if "review_text" in df.columns else ""
    df["review_summary_clean"] = df["review_summary"].fillna("").astype(str).str.strip() if "review_summary" in df.columns else ""
    df["quality_post_purchase"] = df["quality"].apply(lambda v: parse_numeric(v, 1.0, 5.0)) if "quality" in df.columns else np.nan
    df["length_post_purchase"] = df["length_clean"]

    # Outlier counts on key numeric columns (IQR method on non-null values)
    outliers: dict[str, int] = {}
    for col in MODEL_NUMERIC_COLS:
        s = df[col].dropna()
        if len(s) >= 20:
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outliers[col] = int(((s < lo) | (s > hi)).sum())
    report["iqr_outliers_flagged"] = outliers

    # Clean subset for modeling & analytics
    keep_cols = [
        "item_id", "user_id", "fit", "fit_label",
        *MODEL_NUMERIC_COLS, *MODEL_CATEGORICAL_COLS,
        "review_text_clean", "review_summary_clean", "quality_post_purchase", "length_post_purchase",
    ]
    df_clean = df[keep_cols].reset_index(drop=True)

    report["clean_rows"] = int(len(df_clean))
    report["unique_users"] = int(df_clean["user_id"].nunique())
    report["unique_items"] = int(df_clean["item_id"].nunique())
    report["missing_after_numeric_pct"] = {
        col: round(float(df_clean[col].isna().mean() * 100), 2) for col in MODEL_NUMERIC_COLS
    }
    report["class_distribution"] = {
        k: int(v) for k, v in df_clean["fit"].value_counts().reindex(["small", "fit", "large"], fill_value=0).items()
    }
    report["class_distribution_pct"] = {
        k: round(float(v / len(df_clean) * 100), 2) for k, v in report["class_distribution"].items()
    }
    report["category_distribution"] = {
        k: int(v) for k, v in df_clean["category_clean"].value_counts().items()
    }
    return df_clean, report


def split_by_group(
    df: pd.DataFrame,
    group_col: str = "user_id",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign train/val/test split grouped strictly by group_col (no leakage across splits)."""
    df_out = df.copy()
    gss1 = GroupShuffleSplit(n_splits=1, test_size=1.0 - train_ratio, random_state=seed)
    train_idx, temp_idx = next(gss1.split(df_out, groups=df_out[group_col]))

    temp_df = df_out.iloc[temp_idx]
    val_frac_of_temp = val_ratio / (1.0 - train_ratio)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=1.0 - val_frac_of_temp, random_state=seed + 1)
    rel_val_idx, rel_test_idx = next(gss2.split(temp_df, groups=temp_df[group_col]))
    val_idx = temp_idx[rel_val_idx]
    test_idx = temp_idx[rel_test_idx]

    split = np.full(len(df_out), "train", dtype=object)
    split[val_idx] = "val"
    split[test_idx] = "test"
    df_out["split"] = split

    # Assert zero group overlap
    u_train = set(df_out.loc[df_out["split"] == "train", group_col])
    u_val = set(df_out.loc[df_out["split"] == "val", group_col])
    u_test = set(df_out.loc[df_out["split"] == "test", group_col])
    assert u_train.isdisjoint(u_val), f"{group_col} leakage between train and val!"
    assert u_train.isdisjoint(u_test), f"{group_col} leakage between train and test!"
    assert u_val.isdisjoint(u_test), f"{group_col} leakage between val and test!"
    return df_out


def compute_train_only_item_stats(train_df: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free historical item size statistics strictly from training fold."""
    stats = (
        train_df.groupby("item_id", as_index=False)
        .agg(
            item_train_count=("size_num", "count"),
            item_mean_size=("size_num", "mean"),
            item_std_size=("size_num", "std"),
            item_median_waist=("waist_in", "median"),
            item_median_hips=("hips_in", "median"),
            item_median_bra=("bra_size_num", "median"),
            item_median_height=("height_in", "median"),
        )
    )
    stats["item_std_size"] = stats["item_std_size"].fillna(0.0)
    return stats


def add_derived_features(
    df: pd.DataFrame,
    item_stats: pd.DataFrame,
    global_medians: dict[str, float],
) -> pd.DataFrame:
    """Engineer leak-free anthropometric and item-relative features using train-only stats."""
    out = df.merge(item_stats, on="item_id", how="left")

    out["waist_missing"] = out["waist_in"].isna().astype(np.float32)
    out["hips_missing"] = out["hips_in"].isna().astype(np.float32)
    out["bust_missing"] = out["bust_in"].isna().astype(np.float32)
    out["bra_missing"] = out["bra_size_num"].isna().astype(np.float32)
    out["height_missing"] = out["height_in"].isna().astype(np.float32)
    out["shoe_missing"] = out["shoe_size_us"].isna().astype(np.float32)

    waist = out["waist_in"].fillna(global_medians["waist_in"])
    hips = out["hips_in"].fillna(global_medians["hips_in"])
    bra = out["bra_size_num"].fillna(global_medians["bra_size_num"])
    height = out["height_in"].fillna(global_medians["height_in"])

    out["waist_to_hip_ratio"] = waist / hips.clip(lower=1.0)
    out["waist_to_height_ratio"] = waist / height.clip(lower=1.0)
    out["hip_to_height_ratio"] = hips / height.clip(lower=1.0)
    out["bra_minus_waist"] = bra - waist

    item_mean_size = out["item_mean_size"].fillna(global_medians["size_num"])
    item_med_waist = out["item_median_waist"].fillna(global_medians["waist_in"])
    item_med_hips = out["item_median_hips"].fillna(global_medians["hips_in"])
    item_med_bra = out["item_median_bra"].fillna(global_medians["bra_size_num"])

    out["item_train_count"] = out["item_train_count"].fillna(0.0)
    out["item_std_size"] = out["item_std_size"].fillna(0.0)
    out["size_minus_item_mean"] = out["size_num"].fillna(global_medians["size_num"]) - item_mean_size
    out["waist_minus_item_med"] = waist - item_med_waist
    out["hips_minus_item_med"] = hips - item_med_hips
    out["bra_minus_item_med"] = bra - item_med_bra

    # Ensure no forbidden column leaks in downstream selection
    out["item_median_waist"] = item_med_waist
    out["item_median_hips"] = item_med_hips
    out["item_median_bra"] = item_med_bra
    out["item_median_height"] = out["item_median_height"].fillna(global_medians["height_in"])
    out["item_mean_size"] = item_mean_size
    return out


ENGINEERED_NUMERIC_COLS = [
    *MODEL_NUMERIC_COLS,
    "waist_missing",
    "hips_missing",
    "bust_missing",
    "bra_missing",
    "height_missing",
    "shoe_missing",
    "waist_to_hip_ratio",
    "waist_to_height_ratio",
    "hip_to_height_ratio",
    "bra_minus_waist",
    "item_train_count",
    "item_mean_size",
    "item_std_size",
    "size_minus_item_mean",
    "waist_minus_item_med",
    "hips_minus_item_med",
    "bra_minus_item_med",
]


def prepare_and_save_modcloth(
    raw_path: Path,
    processed_dir: Path,
    reports_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Full reproducible preprocessing pipeline saving Parquet files and QA report."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_modcloth_raw(raw_path)
    df_clean, qa_report = validate_and_clean_modcloth(df_raw)
    df_split = split_by_group(df_clean, group_col="user_id", train_ratio=0.70, val_ratio=0.15, seed=seed)

    # Secondary unseen-product split evaluation flag (independent check)
    df_item_split = split_by_group(df_clean, group_col="item_id", train_ratio=0.70, val_ratio=0.15, seed=seed + 10)
    df_split["item_split"] = df_item_split["split"].values

    # Save cleaned dataset
    parquet_path = processed_dir / "modcloth_clean.parquet"
    df_split.to_parquet(parquet_path, index=False)

    # Save reviews subset separately for NLP / FAISS indexing
    reviews_df = df_split.loc[
        df_split["review_text_clean"].str.len() > 10,
        ["item_id", "user_id", "category_clean", "size_num", "fit", "split", "review_text_clean", "review_summary_clean"],
    ].reset_index(drop=True)
    reviews_df.to_parquet(processed_dir / "modcloth_reviews.parquet", index=False)

    qa_report["split_counts_by_user"] = {
        k: int(v) for k, v in df_split["split"].value_counts().items()
    }
    qa_report["split_users"] = {
        s: int(df_split.loc[df_split["split"] == s, "user_id"].nunique()) for s in ["train", "val", "test"]
    }
    qa_report["split_counts_by_item"] = {
        k: int(v) for k, v in df_split["item_split"].value_counts().items()
    }
    qa_report["reviews_with_text"] = int(len(reviews_df))
    qa_report["forbidden_cols_excluded_from_ml"] = sorted(FORBIDDEN_FEATURE_COLS)
    qa_report["parquet_path"] = str(parquet_path)

    report_path = reports_dir / "data_quality_report.json"
    report_path.write_text(json.dumps(qa_report, indent=2), encoding="utf-8")
    return qa_report
