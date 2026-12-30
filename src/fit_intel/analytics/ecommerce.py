"""Evidence-supported e-commerce fit analytics (no fabricated return costs)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_product_fit_summary(df: pd.DataFrame, min_reviews: int = 10) -> pd.DataFrame:
    """Product-wise fit distribution and sizing inconsistency indicators."""
    counts = (
        df.groupby(["item_id", "category_clean", "fit"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["small", "fit", "large"], fill_value=0)
        .reset_index()
    )
    counts["total_records"] = counts["small"] + counts["fit"] + counts["large"]
    counts = counts.loc[counts["total_records"] >= min_reviews].copy()

    counts["small_rate"] = counts["small"] / counts["total_records"]
    counts["fit_rate"] = counts["fit"] / counts["total_records"]
    counts["large_rate"] = counts["large"] / counts["total_records"]
    counts["non_fit_rate"] = 1.0 - counts["fit_rate"]

    # Shannon entropy of [small, fit, large] (0 = completely consistent, ln(3)~1.099 = max inconsistency)
    p = counts[["small_rate", "fit_rate", "large_rate"]].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p > 0, np.log(p), 0.0)
    counts["fit_entropy"] = -(p * log_p).sum(axis=1)

    # Directional bias: negative -> runs small, positive -> runs large
    counts["directional_bias"] = counts["large_rate"] - counts["small_rate"]

    def classify_risk(row: pd.Series) -> str:
        if row["non_fit_rate"] >= 0.45:
            return "high_fit_mismatch_risk"
        if row["non_fit_rate"] >= 0.30:
            return "moderate_fit_mismatch_risk"
        return "low_fit_mismatch_risk"

    counts["fit_risk_tier"] = counts.apply(classify_risk, axis=1)
    return counts.sort_values(
        ["non_fit_rate", "total_records"], ascending=[False, False]
    ).reset_index(drop=True)


def compute_category_fit_summary(df: pd.DataFrame) -> pd.DataFrame:
    counts = (
        df.groupby(["category_clean", "fit"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["small", "fit", "large"], fill_value=0)
        .reset_index()
    )
    counts["total_records"] = counts["small"] + counts["fit"] + counts["large"]
    counts["small_pct"] = (counts["small"] / counts["total_records"] * 100).round(2)
    counts["fit_pct"] = (counts["fit"] / counts["total_records"] * 100).round(2)
    counts["large_pct"] = (counts["large"] / counts["total_records"] * 100).round(2)
    counts["non_fit_pct"] = (100.0 - counts["fit_pct"]).round(2)
    return counts.sort_values("total_records", ascending=False).reset_index(drop=True)


def compute_customer_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Simple, transparent customer segmentation by purchase history & measurement availability."""
    user_stats = (
        df.assign(fitted=df.fit_label.eq(1), measured=df.waist_in.notna())
        .groupby("user_id", as_index=False)
        .agg(
            purchases=("item_id", "count"),
            categories_explored=("category_clean", "nunique"),
            fit_rate=("fitted", "mean"),
            has_measurements=("measured", "any"),
            mean_size=("size_num", "mean"),
        )
    )

    user_stats["segment"] = np.select(
        [user_stats.purchases >= 5, user_stats.purchases >= 2, user_stats.has_measurements],
        ["frequent_shopper", "repeat_shopper", "measured_first_time"],
        default="sparse_first_time",
    )
    summary = user_stats.groupby("segment", as_index=False).agg(
        customer_count=("user_id", "count"),
        avg_purchases=("purchases", "mean"),
        avg_fit_rate=("fit_rate", "mean"),
        avg_size=("mean_size", "mean"),
    )
    summary["avg_purchases"] = summary["avg_purchases"].round(2)
    summary["avg_fit_rate"] = (summary["avg_fit_rate"] * 100).round(2)
    summary["avg_size"] = summary["avg_size"].round(2)
    return summary.sort_values("customer_count", ascending=False).reset_index(drop=True)


def build_analytics_overview(df: pd.DataFrame) -> dict[str, Any]:
    cat_df = compute_category_fit_summary(df)
    prod_df = compute_product_fit_summary(df, min_reviews=20)
    seg_df = compute_customer_segments(df)
    return {
        "total_records": int(len(df)),
        "unique_users": int(df["user_id"].nunique()),
        "unique_items": int(df["item_id"].nunique()),
        "overall_fit_pct": round(float((df["fit"] == "fit").mean() * 100), 2),
        "overall_small_pct": round(float((df["fit"] == "small").mean() * 100), 2),
        "overall_large_pct": round(float((df["fit"] == "large").mean() * 100), 2),
        "categories": cat_df.to_dict(orient="records"),
        "top_risk_products": prod_df.head(20).to_dict(orient="records"),
        "customer_segments": seg_df.to_dict(orient="records"),
        "disclaimer": (
            "Fit-mismatch rates reflect historical self-reported fit labels ('small' or 'large'), "
            "NOT confirmed product returns. Return costs and inventory optimization require "
            "real transaction/return/cost datasets."
        ),
    }
