"""Reusable SHAP helper for tree-based models (distinct from rule-based chart explanations)."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_global_shap(
    model: Any,
    X_sample: np.ndarray,
    feature_names: list[str],
    top_k: int = 18,
) -> list[dict[str, Any]]:
    if model.__class__.__name__ == "CatBoostClassifier":
        from catboost import Pool

        sv = np.asarray(
            model.get_feature_importance(Pool(X_sample), type="ShapValues", thread_count=1)
        )
        # Drop trailing expected-value column
        sv = sv[:, :, :-1] if sv.ndim == 3 else sv[:, :-1]
        mean_abs = np.abs(sv).mean(axis=(0, 1)) if sv.ndim == 3 else np.abs(sv).mean(axis=0)
    else:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_sample)
        if isinstance(shap_vals, list):
            mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
        else:
            sv = np.asarray(shap_vals)
            mean_abs = np.abs(sv).mean(axis=(0, 2)) if sv.ndim == 3 else np.abs(sv).mean(axis=0)

    order = np.argsort(mean_abs)[::-1][:top_k]
    return [
        {"feature": feature_names[int(i)], "mean_abs_shap": round(float(mean_abs[int(i)]), 5)}
        for i in order
    ]
