"""Standalone inference service for trained fit prediction models + local SHAP."""

from __future__ import annotations

import json
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fit_intel.data.preprocessing import (
    add_derived_features,
    normalize_category,
    normalize_cup_size,
)

LABEL_NAMES = ["small", "fit", "large"]


class FitPredictor:
    """Loads persisted preprocessing pipeline, item stats, and trained model artifacts."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self.preprocessor: Any = None
        self.item_stats: pd.DataFrame | None = None
        self.feature_schema: dict[str, Any] = {}
        self.best_model_info: dict[str, Any] = {}
        self._known_item_ids: set[str] = set()
        self.models: dict[str, Any] = {}
        self.loaded = False

    def _model_artifact_exists(self, name: str) -> bool:
        if name == "size_fit_net":
            return (self.artifacts_dir / "size_fit_net.pt").is_file() and (
                self.artifacts_dir / "size_fit_net_meta.joblib"
            ).is_file()
        if name == "catboost":
            return (self.artifacts_dir / "catboost.cbm").is_file() or (
                self.artifacts_dir / "catboost.joblib"
            ).is_file()
        return (self.artifacts_dir / f"{name}.joblib").is_file()

    def available_models(self) -> list[str]:
        dependencies = {
            "category": None, "majority_baseline": None, "logistic_regression": None,
            "random_forest": None, "xgboost": "xgboost", "lightgbm": "lightgbm",
            "catboost": "catboost", "size_fit_net": "torch",
        }
        return [
            name for name, package in dependencies.items()
            if self._model_artifact_exists(name) and (not package or find_spec(package))
        ]

    def load(self) -> bool:
        self.loaded = False
        prep_path = self.artifacts_dir / "preprocessor.joblib"
        stats_path = self.artifacts_dir / "train_item_stats.parquet"
        schema_path = self.artifacts_dir / "feature_schema.json"
        best_path = self.artifacts_dir / "best_model_info.json"
        if not (
            prep_path.exists()
            and stats_path.exists()
            and schema_path.exists()
            and best_path.exists()
        ):
            return False

        self.preprocessor = joblib.load(prep_path)
        self.item_stats = pd.read_parquet(stats_path)
        self._known_item_ids = set(self.item_stats["item_id"].astype(str))
        self.feature_schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.best_model_info = json.loads(best_path.read_text(encoding="utf-8"))
        if list(self.preprocessor.get_feature_names_out()) != self.feature_schema["feature_names"]:
            return False
        best = self.best_model_info["best_model"]
        if best not in self.available_models():
            return False
        self.loaded = True
        return True

    def _get_model(self, model_name: str | None = None) -> tuple[str, Any]:
        if not self.loaded and not self.load():
            raise RuntimeError("Model artifacts not found. Run -m scripts.bootstrap first.")
        name = model_name or self.best_model_info["best_model"]
        if name not in self.available_models():
            raise ValueError("Unsupported model")
        if name in self.models:
            return name, self.models[name]

        if name == "catboost":
            cbm_path = self.artifacts_dir / "catboost.cbm"
            if cbm_path.is_file():
                from catboost import CatBoostClassifier

                clf = CatBoostClassifier()
                clf.load_model(str(cbm_path))
                self.models[name] = clf
                return name, clf
            joblib_path = self.artifacts_dir / "catboost.joblib"
            if joblib_path.is_file():
                clf = joblib.load(joblib_path)
                self.models[name] = clf
                return name, clf

        joblib_path = self.artifacts_dir / f"{name}.joblib"
        if joblib_path.exists():
            clf = joblib.load(joblib_path)
            self.models[name] = clf
            return name, clf

        if name == "size_fit_net":
            import torch

            from fit_intel.models.size_fit_net import SFNet

            ckpt = torch.load(
                self.artifacts_dir / "size_fit_net.pt", map_location="cpu", weights_only=True
            )
            meta = joblib.load(self.artifacts_dir / "size_fit_net_meta.joblib")
            model = SFNet(ckpt["model_config"])
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            bundle = {"model": model, "meta": meta}
            self.models[name] = bundle
            return name, bundle

        raise ValueError(f"Requested model '{name}' artifact not found.")

    def predict(
        self,
        waist_in: float | None = None,
        hips_in: float | None = None,
        bust_in: float | None = None,
        bra_size_num: float | None = None,
        height_in: float | None = None,
        shoe_size_us: float | None = None,
        size_num: float = 8.0,
        cup_size: str = "unknown",
        category: str = "dresses",
        item_id: str | None = None,
        model_name: str | None = None,
        include_shap: bool = True,
    ) -> dict[str, Any]:
        if not self.loaded and not self.load():
            raise RuntimeError("Model artifacts not found. Run -m scripts.bootstrap first.")

        assert self.item_stats is not None
        item_id_clean = str(item_id).strip() if item_id else "__unseen_item__"
        known_item = item_id_clean in self._known_item_ids

        raw_row = pd.DataFrame(
            [
                {
                    "item_id": item_id_clean,
                    "waist_in": np.nan if waist_in is None else float(waist_in),
                    "hips_in": np.nan if hips_in is None else float(hips_in),
                    "bust_in": np.nan if bust_in is None else float(bust_in),
                    "bra_size_num": np.nan if bra_size_num is None else float(bra_size_num),
                    "height_in": np.nan if height_in is None else float(height_in),
                    "shoe_size_us": np.nan if shoe_size_us is None else float(shoe_size_us),
                    "size_num": float(size_num),
                    "cup_size_clean": normalize_cup_size(None if not cup_size or cup_size.strip().lower() == "unknown" else cup_size),
                    "category_clean": normalize_category(category),
                }
            ]
        )

        feat_df = add_derived_features(
            raw_row, self.item_stats, self.feature_schema["global_medians"]
        )
        if model_name == "auto":
            model_name = None
        if not known_item and not model_name:
            model_name = "category"
        chosen_name, model_obj = self._get_model(model_name)
        warnings: list[str] = []

        prep = self.preprocessor
        if chosen_name == "category":
            from fit_intel.models.cold import category_features

            stats, medians, prep, model_obj = model_obj
            feat_df = category_features(raw_row, stats, medians)
            warnings.append("Category model uses purchase statistics without product history.")
        elif not known_item:
            warnings.append(
                "Unseen/new product ID: using training-set median item statistics (cold-start)."
            )
        if raw_row.category_clean.iloc[0] not in self.feature_schema["available_categories"]:
            warnings.append("Unknown category. Estimates may be unreliable.")
        missing_count = sum(v is None for v in [waist_in, hips_in, bra_size_num, height_in])
        if missing_count >= 2:
            warnings.append(
                f"{missing_count} core measurements missing; imputed using training-set medians."
            )
        if waist_in is not None and hips_in is not None and waist_in > hips_in + 6.0:
            warnings.append(
                "Conflicting body measurements: waist exceeds hips by more than 6 in. Verify units and inputs."
            )
        if bust_in is not None and bra_size_num is not None and abs(bust_in - bra_size_num) > 12.0:
            warnings.append(
                "Conflicting body measurements: bust and bra band differ by more than 12 in. Verify inputs."
            )

        if chosen_name == "size_fit_net":
            import torch

            sf_model = model_obj["model"]
            meta = model_obj["meta"]
            u_num = (
                meta["user_scaler"]
                .transform(meta["user_imputer"].transform(feat_df[meta["user_num_cols"]]))
                .astype(np.float32)
            )
            i_num = (
                meta["item_scaler"]
                .transform(meta["item_imputer"].transform(feat_df[meta["item_num_cols"]]))
                .astype(np.float32)
            )
            cup_idx = meta["cup_vocab"].get(str(feat_df["cup_size_clean"].iloc[0]), 0)
            item_idx = meta["item_vocab"].get(item_id_clean, 0)
            cat_idx = meta["cat_vocab"].get(str(feat_df["category_clean"].iloc[0]), 0)
            batch = {
                "user_id": torch.tensor([0], dtype=torch.long),  # Unseen customer cold-start
                "cup_size": torch.tensor([cup_idx], dtype=torch.long),
                "user_numeric": torch.tensor(u_num, dtype=torch.float32),
                "item_id": torch.tensor([item_idx], dtype=torch.long),
                "category": torch.tensor([cat_idx], dtype=torch.long),
                "item_numeric": torch.tensor(i_num, dtype=torch.float32),
            }
            with torch.no_grad():
                _, probs_t = sf_model(batch)
            probs = probs_t.numpy()[0]
            local_shap: list[dict[str, Any]] = []
        else:
            X = prep.transform(feat_df)
            if chosen_name == "catboost":
                # Pin single thread for deterministic, safe concurrent serving on Windows & containers
                probs = model_obj.predict_proba(X, thread_count=1)[0]
            else:
                probs = model_obj.predict_proba(X)[0]
            local_shap = []
            if include_shap and chosen_name in {"lightgbm", "xgboost", "random_forest", "catboost"}:
                try:
                    pred_idx = int(np.argmax(probs))
                    if chosen_name == "catboost":
                        # Use CatBoost's native exact ShapValues calculator to avoid a native access
                        # violation in shap.TreeExplainer when parsing CatBoost trees on Windows.
                        from catboost import Pool

                        sv_cb = np.asarray(
                            model_obj.get_feature_importance(
                                Pool(X), type="ShapValues", thread_count=1
                            )
                        )
                        row_sv = (
                            sv_cb[0, pred_idx, :-1] if sv_cb.ndim == 3 else sv_cb[0, :-1]
                        )
                    else:
                        import shap

                        explainer = shap.TreeExplainer(model_obj)
                        sv = explainer.shap_values(X)
                        if isinstance(sv, list):
                            row_sv = np.asarray(sv[pred_idx])[0]
                        else:
                            arr = np.asarray(sv)
                            row_sv = arr[0, :, pred_idx] if arr.ndim == 3 else arr[0]
                    fnames = self.feature_schema["feature_names"]
                    top_idx = np.argsort(np.abs(row_sv))[::-1][:8]
                    local_shap = [
                        {"feature": fnames[int(i)], "shap_impact": round(float(row_sv[int(i)]), 4)}
                        for i in top_idx
                    ]
                except Exception:
                    warnings.append("SHAP unavailable for this prediction.")
                    local_shap = []

        pred_idx = int(np.argmax(probs))
        # ModCloth-specific scope note
        warnings.append(
            "ML prediction trained on ModCloth women's apparel data; do not extrapolate to unrelated brands."
        )
        return {
            "model_used": chosen_name,
            "predicted_fit": LABEL_NAMES[pred_idx],
            "class_probabilities": {LABEL_NAMES[i]: round(float(probs[i]), 4) for i in range(3)},
            "known_product": known_item,
            "method": "supervised_ml_modcloth",
            "local_shap_top_features": local_shap,
            "warnings": warnings,
        }
