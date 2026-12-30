"""Training and benchmarking pipeline for classical ML, GBDTs, and PyTorch SizeFitNet."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from fit_intel.data.preprocessing import (
    ENGINEERED_NUMERIC_COLS,
    MODEL_CATEGORICAL_COLS,
    add_derived_features,
    compute_train_only_item_stats,
)

if TYPE_CHECKING:
    from fit_intel.models.size_fit_net import (
        FitTensorDataset,
    )

LABEL_NAMES = ["small", "fit", "large"]


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def compute_all_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, Any]:
    y_pred = y_proba.argmax(axis=-1)
    y_proba_clipped = np.clip(y_proba, 1e-7, 1.0 - 1e-7)
    y_proba_clipped = y_proba_clipped / y_proba_clipped.sum(axis=-1, keepdims=True)
    try:
        auc_macro = float(
            roc_auc_score(y_true, y_proba_clipped, multi_class="ovr", average="macro")
        )
    except ValueError:
        auc_macro = float("nan")

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "per_class_f1": {
            LABEL_NAMES[i]: round(float(v), 4)
            for i, v in enumerate(
                f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
            )
        },
        "roc_auc_ovr_macro": round(auc_macro, 4) if not np.isnan(auc_macro) else None,
        "log_loss": round(float(log_loss(y_true, y_proba_clipped, labels=[0, 1, 2])), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, ENGINEERED_NUMERIC_COLS),
            ("cat", cat_pipe, MODEL_CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def _encode_vocab(
    series: pd.Series, vocab: dict[str, int] | None = None
) -> tuple[np.ndarray, dict[str, int]]:
    """Map categorical IDs to integer indices with 0 reserved for <UNK>."""
    if vocab is None:
        unique_vals = sorted(series.astype(str).unique().tolist())
        vocab = {v: i + 1 for i, v in enumerate(unique_vals)}
    arr = series.astype(str).map(vocab).fillna(0).astype(np.int64).to_numpy()
    return arr, vocab


def _build_sfnet_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[FitTensorDataset, FitTensorDataset, FitTensorDataset, dict[str, Any], dict[str, Any]]:
    from fit_intel.models.size_fit_net import FitTensorDataset

    user_num_cols = [
        "waist_in",
        "hips_in",
        "bra_size_num",
        "height_in",
        "shoe_size_us",
        "waist_missing",
        "hips_missing",
        "bra_missing",
        "height_missing",
        "waist_to_hip_ratio",
        "waist_to_height_ratio",
        "hip_to_height_ratio",
    ]
    item_num_cols = [
        "size_num",
        "item_train_count",
        "item_mean_size",
        "item_std_size",
        "size_minus_item_mean",
        "waist_minus_item_med",
        "hips_minus_item_med",
        "bra_minus_item_med",
    ]

    user_imputer = SimpleImputer(strategy="median")
    user_scaler = StandardScaler()
    u_tr = user_scaler.fit_transform(user_imputer.fit_transform(train_df[user_num_cols])).astype(
        np.float32
    )
    u_va = user_scaler.transform(user_imputer.transform(val_df[user_num_cols])).astype(np.float32)
    u_te = user_scaler.transform(user_imputer.transform(test_df[user_num_cols])).astype(np.float32)

    item_imputer = SimpleImputer(strategy="median")
    item_scaler = StandardScaler()
    i_tr = item_scaler.fit_transform(item_imputer.fit_transform(train_df[item_num_cols])).astype(
        np.float32
    )
    i_va = item_scaler.transform(item_imputer.transform(val_df[item_num_cols])).astype(np.float32)
    i_te = item_scaler.transform(item_imputer.transform(test_df[item_num_cols])).astype(np.float32)

    user_tr, user_vocab = _encode_vocab(train_df["user_id"])
    user_va, _ = _encode_vocab(val_df["user_id"], user_vocab)
    user_te, _ = _encode_vocab(test_df["user_id"], user_vocab)

    cup_tr, cup_vocab = _encode_vocab(train_df["cup_size_clean"])
    cup_va, _ = _encode_vocab(val_df["cup_size_clean"], cup_vocab)
    cup_te, _ = _encode_vocab(test_df["cup_size_clean"], cup_vocab)

    item_tr, item_vocab = _encode_vocab(train_df["item_id"])
    item_va, _ = _encode_vocab(val_df["item_id"], item_vocab)
    item_te, _ = _encode_vocab(test_df["item_id"], item_vocab)

    cat_tr, cat_vocab = _encode_vocab(train_df["category_clean"])
    cat_va, _ = _encode_vocab(val_df["category_clean"], cat_vocab)
    cat_te, _ = _encode_vocab(test_df["category_clean"], cat_vocab)

    tr_ds = FitTensorDataset(
        user_tr, cup_tr, u_tr, item_tr, cat_tr, i_tr, train_df["fit_label"].to_numpy()
    )
    va_ds = FitTensorDataset(
        user_va, cup_va, u_va, item_va, cat_va, i_va, val_df["fit_label"].to_numpy()
    )
    te_ds = FitTensorDataset(
        user_te, cup_te, u_te, item_te, cat_te, i_te, test_df["fit_label"].to_numpy()
    )

    model_cfg = {
        "embedding_dim": 12,
        "num_user_emb": len(user_vocab) + 1,
        "num_cup_size_emb": len(cup_vocab) + 1,
        "num_item_emb": len(item_vocab) + 1,
        "num_category_emb": len(cat_vocab) + 1,
        "num_user_numeric": len(user_num_cols),
        "num_item_numeric": len(item_num_cols),
        "user_pathway": [128, 64],
        "item_pathway": [128, 64],
        "combined_pathway": [128, 64, 32],
        "activation": "relu",
        "dropout": 0.30,
        "use_layer_norm": True,
        "num_targets": 3,
    }
    meta = {
        "user_num_cols": user_num_cols,
        "item_num_cols": item_num_cols,
        "user_imputer": user_imputer,
        "user_scaler": user_scaler,
        "item_imputer": item_imputer,
        "item_scaler": item_scaler,
        "cup_vocab": cup_vocab,
        "item_vocab": item_vocab,
        "cat_vocab": cat_vocab,
    }
    return tr_ds, va_ds, te_ds, model_cfg, meta


def run_benchmark(
    parquet_path: Path,
    artifacts_dir: Path,
    reports_dir: Path,
    seed: int = 42,
    run_sfnet: bool = True,
    compact: bool = False,
) -> dict[str, Any]:
    """Train all models strictly on train split, select best by val macro F1, test once."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(parquet_path)
    raw_train = df.loc[df["split"] == "train"].reset_index(drop=True)
    raw_val = df.loc[df["split"] == "val"].reset_index(drop=True)
    raw_test = df.loc[df["split"] == "test"].reset_index(drop=True)

    # Fit train-only statistics & medians (zero leakage!)
    global_medians = {
        col: float(raw_train[col].median())
        for col in [
            "waist_in",
            "hips_in",
            "bust_in",
            "bra_size_num",
            "height_in",
            "shoe_size_us",
            "size_num",
        ]
    }
    item_stats = compute_train_only_item_stats(raw_train)

    from fit_intel.models.cold import train_cold

    train_cold(df, artifacts_dir, reports_dir)
    train_df = add_derived_features(raw_train, item_stats, global_medians)
    val_df = add_derived_features(raw_val, item_stats, global_medians)
    test_df = add_derived_features(raw_test, item_stats, global_medians)

    y_train = train_df["fit_label"].to_numpy(dtype=np.int64)
    y_val = val_df["fit_label"].to_numpy(dtype=np.int64)
    y_test = test_df["fit_label"].to_numpy(dtype=np.int64)
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(train_df)
    X_val = preprocessor.transform(val_df)
    X_test = preprocessor.transform(test_df)

    feature_names: list[str] = list(preprocessor.get_feature_names_out())

    # Save preprocessing context for inference & SHAP
    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")
    item_stats.to_parquet(artifacts_dir / "train_item_stats.parquet", index=False)
    (artifacts_dir / "feature_schema.json").write_text(
        json.dumps(
            {
                "numeric_cols": ENGINEERED_NUMERIC_COLS,
                "categorical_cols": MODEL_CATEGORICAL_COLS,
                "feature_names": feature_names,
                "global_medians": global_medians,
                "label_names": LABEL_NAMES,
                "available_categories": sorted(raw_train["category_clean"].unique().tolist()),
                "available_cup_sizes": sorted(raw_train["cup_size_clean"].unique().tolist()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    models_spec: list[tuple[str, Any, bool]] = [
        ("majority_baseline", DummyClassifier(strategy="most_frequent"), False),
        (
            "logistic_regression",
            LogisticRegression(max_iter=500, class_weight="balanced", C=0.5, random_state=seed),
            False,
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=14,
                min_samples_leaf=8,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed,
            ),
            False,
        ),
    ]

    try:
        from xgboost import XGBClassifier

        models_spec.append(
            (
                "xgboost",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.06,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    objective="multi:softprob",
                    num_class=3,
                    eval_metric="mlogloss",
                    tree_method="hist",
                    n_jobs=4,
                    random_state=seed,
                ),
                True,
            )
        )
    except Exception as exc:
        print(f"[SKIP] XGBoost unavailable: {exc}")

    try:
        from lightgbm import LGBMClassifier

        models_spec.append(
            (
                "lightgbm",
                LGBMClassifier(
                    n_estimators=300,
                    num_leaves=31,
                    learning_rate=0.06,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    class_weight="balanced",
                    n_jobs=4,
                    random_state=seed,
                    verbose=-1,
                ),
                False,
            )
        )
    except Exception as exc:
        print(f"[SKIP] LightGBM unavailable: {exc}")

    try:
        from catboost import CatBoostClassifier

        models_spec.append(
            (
                "catboost",
                CatBoostClassifier(
                    iterations=350,
                    depth=6,
                    learning_rate=0.08,
                    auto_class_weights="Balanced",
                    loss_function="MultiClass",
                    random_seed=seed,
                    thread_count=4,
                    verbose=0,
                ),
                False,
            )
        )
    except Exception as exc:
        print(f"[SKIP] CatBoost unavailable: {exc}")

    if compact:
        models_spec = [m for m in models_spec if m[0] == "xgboost"]
        if not models_spec:
            raise RuntimeError("XGBoost required")
    results: list[dict[str, Any]] = []
    trained_objects: dict[str, Any] = {}
    val_probas: dict[str, np.ndarray] = {}
    test_probas: dict[str, np.ndarray] = {}

    for name, clf, use_sw in models_spec:
        print(f"\n[TRAIN] {name} ...")
        rss_before = get_rss_mb()
        t0 = time.perf_counter()
        if use_sw:
            clf.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            clf.fit(X_train, y_train)
        train_s = time.perf_counter() - t0
        rss_after = get_rss_mb()

        val_p = clf.predict_proba(X_val)
        t_inf0 = time.perf_counter()
        test_p = clf.predict_proba(X_test)
        inf_ms_per_sample = (time.perf_counter() - t_inf0) * 1000.0 / max(len(X_test), 1)

        val_m = compute_all_metrics(y_val, val_p)
        test_m = compute_all_metrics(y_test, test_p)
        rec = {
            "model": name,
            "val": val_m,
            "test": test_m,
            "train_time_s": round(train_s, 3),
            "inference_ms_per_sample": round(inf_ms_per_sample, 5),
            "rss_mb_after": round(rss_after, 1),
            "rss_delta_mb": round(rss_after - rss_before, 1),
        }
        results.append(rec)
        trained_objects[name] = clf
        val_probas[name] = val_p
        test_probas[name] = test_p
        print(
            f"  VAL macro_f1={val_m['macro_f1']:.4f} acc={val_m['accuracy']:.4f} auc={val_m['roc_auc_ovr_macro']} | "
            f"TEST macro_f1={test_m['macro_f1']:.4f} | time={train_s:.2f}s"
        )
        joblib.dump(clf, artifacts_dir / f"{name}.joblib")

    # PyTorch SizeFitNet (MIT-adapted)
    sfnet_history: list[dict[str, float]] = []
    if run_sfnet and not compact:
        import torch

        from fit_intel.models.size_fit_net import SFNetTrainConfig, predict_sfnet_proba, train_sfnet

        print("\n[TRAIN] size_fit_net (PyTorch CPU, adapted MIT SFNet) ...")
        tr_ds, va_ds, te_ds, sf_model_cfg, sf_meta = _build_sfnet_datasets(
            train_df, val_df, test_df
        )
        sf_train_cfg = SFNetTrainConfig(max_epochs=10, patience=3, batch_size=512, seed=seed)
        rss_before = get_rss_mb()
        t0 = time.perf_counter()
        sf_model, sfnet_history = train_sfnet(tr_ds, va_ds, sf_model_cfg, sf_train_cfg)
        train_s = time.perf_counter() - t0
        rss_after = get_rss_mb()

        val_p = predict_sfnet_proba(sf_model, va_ds)
        t_inf0 = time.perf_counter()
        test_p = predict_sfnet_proba(sf_model, te_ds)
        inf_ms_per_sample = (time.perf_counter() - t_inf0) * 1000.0 / max(len(te_ds), 1)

        val_m = compute_all_metrics(y_val, val_p)
        test_m = compute_all_metrics(y_test, test_p)
        rec = {
            "model": "size_fit_net",
            "val": val_m,
            "test": test_m,
            "train_time_s": round(train_s, 3),
            "inference_ms_per_sample": round(inf_ms_per_sample, 5),
            "rss_mb_after": round(rss_after, 1),
            "rss_delta_mb": round(rss_after - rss_before, 1),
        }
        results.append(rec)
        val_probas["size_fit_net"] = val_p
        test_probas["size_fit_net"] = test_p
        print(
            f"  VAL macro_f1={val_m['macro_f1']:.4f} acc={val_m['accuracy']:.4f} auc={val_m['roc_auc_ovr_macro']} | "
            f"TEST macro_f1={test_m['macro_f1']:.4f} | time={train_s:.2f}s"
        )
        torch.save(
            {"state_dict": sf_model.state_dict(), "model_config": sf_model_cfg},
            artifacts_dir / "size_fit_net.pt",
        )
        joblib.dump(sf_meta, artifacts_dir / "size_fit_net_meta.joblib")

    # Select best model strictly on VALIDATION macro F1 (excluding majority baseline if others exist)
    ranked = sorted(results, key=lambda r: r["val"]["macro_f1"], reverse=True)
    best_model_name = next(r["model"] for r in ranked if r["model"] != "catboost")

    # Best tree model for SHAP explanations
    tree_candidates = [r for r in ranked if r["model"] in {"lightgbm", "xgboost", "random_forest"}]
    best_tree_name = tree_candidates[0]["model"] if tree_candidates else None

    # Secondary unseen-product evaluation using the best tabular model (quick leak-free check)
    unseen_item_eval: dict[str, Any] = {}
    if not compact and best_tree_name and "item_split" in df.columns:
        print("\n[EVAL] Unseen-product check using lightgbm_cold_start_items ...")
        it_tr = df.loc[df["item_split"] == "train"].reset_index(drop=True)
        it_te = df.loc[df["item_split"] == "test"].reset_index(drop=True)
        it_meds = {
            col: float(it_tr[col].median())
            for col in [
                "waist_in",
                "hips_in",
                "bust_in",
                "bra_size_num",
                "height_in",
                "shoe_size_us",
                "size_num",
            ]
        }
        # Item stats strictly unavailable for unseen test items -> pass empty stats to simulate true cold-start items
        empty_stats = compute_train_only_item_stats(it_tr.iloc[0:0])
        it_tr_f = add_derived_features(it_tr, compute_train_only_item_stats(it_tr), it_meds)
        it_te_f = add_derived_features(it_te, empty_stats, it_meds)

        prep_it = build_preprocessor()
        X_it_tr = prep_it.fit_transform(it_tr_f)
        X_it_te = prep_it.transform(it_te_f)
        y_it_tr = it_tr_f["fit_label"].to_numpy(dtype=np.int64)
        y_it_te = it_te_f["fit_label"].to_numpy(dtype=np.int64)

        from lightgbm import LGBMClassifier

        probe = LGBMClassifier(
            n_estimators=200,
            num_leaves=31,
            learning_rate=0.06,
            class_weight="balanced",
            n_jobs=4,
            random_state=seed,
            verbose=-1,
        )
        probe.fit(X_it_tr, y_it_tr)
        unseen_item_eval = {
            "model": "lightgbm_cold_start_items",
            "test_items": int(it_te["item_id"].nunique()),
            "test_rows": int(len(it_te)),
            "metrics": compute_all_metrics(y_it_te, probe.predict_proba(X_it_te)),
        }
        print(f"  UNSEEN-ITEM macro_f1={unseen_item_eval['metrics']['macro_f1']:.4f}")

    # Save global feature importance / SHAP summary for best tree model
    shap_summary: dict[str, Any] = {}
    if best_tree_name and best_tree_name in trained_objects:
        try:
            import shap

            sample_n = min(400, len(X_val))
            rng = np.random.default_rng(seed)
            sidx = rng.choice(len(X_val), size=sample_n, replace=False)
            X_sample = X_val[sidx]
            explainer = shap.TreeExplainer(trained_objects[best_tree_name])
            shap_vals = explainer.shap_values(X_sample)
            # Handle both list-of-arrays and 3D ndarray across SHAP versions
            if isinstance(shap_vals, list):
                mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
            else:
                sv = np.asarray(shap_vals)
                mean_abs = np.abs(sv).mean(axis=(0, 2)) if sv.ndim == 3 else np.abs(sv).mean(axis=0)
            top_order = np.argsort(mean_abs)[::-1][:18]
            shap_summary = {
                "model": best_tree_name,
                "sample_size": sample_n,
                "features": [
                    {
                        "feature": feature_names[int(i)],
                        "mean_abs_shap": round(float(mean_abs[int(i)]), 5),
                    }
                    for i in top_order
                ],
            }
            (artifacts_dir / "shap_global.json").write_text(
                json.dumps(shap_summary, indent=2), encoding="utf-8"
            )
        except Exception as exc:
            shap_summary = {"error": str(exc)}

    summary = {
        "best_model_by_val_macro_f1": best_model_name,
        "best_tree_model_for_shap": best_tree_name,
        "split_policy": "GroupShuffleSplit by user_id (70/15/15) — zero customer overlap",
        "forbidden_features_excluded": [
            "quality",
            "length",
            "review_text",
            "review_summary",
            "fit",
            "user_name",
        ],
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "models": ranked,
        "sfnet_history": sfnet_history,
        "unseen_product_eval": unseen_item_eval,
        "shap_global": shap_summary,
    }
    (reports_dir / "model_benchmark.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (artifacts_dir / "best_model_info.json").write_text(
        json.dumps(
            {
                "best_model": best_model_name,
                "best_tree_model": best_tree_name,
                "label_names": LABEL_NAMES,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary
