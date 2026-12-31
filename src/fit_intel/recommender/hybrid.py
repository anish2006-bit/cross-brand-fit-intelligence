"""Hybrid cross-brand recommendation engine & transparent men's rule-based fit estimator.

Explicitly separates heuristic compatibility scores (0-100) from calibrated ML probabilities.
Never transfers ModCloth women's ML predictions or review text to unrelated brands or men's items.
"""

from __future__ import annotations

from typing import Any

from fit_intel.recommender.cross_brand import (
    CATEGORY_PRIMARY_MEASURE,
    recommend_for_chart,
    to_cm,
    to_inches,
)

DEFAULT_HYBRID_WEIGHTS: dict[str, float] = {
    "chart_fit": 0.45,
    "coverage": 0.20,
    "preference": 0.15,
    "history": 0.20,
}

FIT_PREF_MAP = {
    "slim": "tight",
    "tight": "tight",
    "fitted": "tight",
    "regular": "regular",
    "loose": "loose",
    "relaxed": "loose",
    "oversized": "loose",
}


def normalize_preferred_fit(preferred_fit: str) -> str:
    return FIT_PREF_MAP.get(str(preferred_fit or "regular").strip().lower(), "regular")


def _fit_delta_to_label(delta_in: float) -> str:
    if delta_in > 0.35:
        return "small"  # body is larger than garment size range -> size runs small
    if delta_in < -0.35:
        return "large"  # body is smaller than garment size range -> size runs large
    return "fit"


def estimate_mens_rule_based_fit(
    charts_data: dict[str, Any],
    chest: float | None = None,
    waist: float | None = None,
    hips: float | None = None,
    height: float | None = None,
    unit: str = "in",
    brand: str = "Nike",
    category: str = "tops",
    selected_size: str = "M",
) -> dict[str, Any]:
    """Transparent rule-based fit estimate for men's garments (NOT a trained ML model).

    Used as the honest fallback while no legally reusable public men's observed-fit tabular
    dataset is available for supervised ML training.
    """
    measurements_in = {
        "chest": to_inches(chest, unit),
        "waist": to_inches(waist, unit),
        "hips": to_inches(hips, unit),
        "height": to_inches(height, unit),
    }
    cat_l = str(category or "tops").strip().lower()
    brand_l = str(brand or "Nike").strip().lower()
    sel_clean = str(selected_size or "").strip().upper()

    chart = next(
        (
            c
            for c in charts_data.get("charts", [])
            if c["gender"].lower() == "men"
            and c["brand"].lower() == brand_l
            and c["category"].lower() == cat_l
        ),
        None,
    )
    if chart is None:
        supported = sorted(
            {
                f"{c['brand']} ({c['category']})"
                for c in charts_data.get("charts", [])
                if c["gender"].lower() == "men"
            }
        )
        raise ValueError(
            f"Unsupported men's chart '{brand} / {category}'. Supported: {', '.join(supported)}."
        )

    sizes = chart["sizes"]
    size_idx = next(
        (i for i, s in enumerate(sizes) if s["label"].upper() == sel_clean),
        None,
    )
    if size_idx is None:
        valid_labels = [s["label"] for s in sizes]
        raise ValueError(
            f"Size '{selected_size}' not in {chart['brand']} men's {chart['category']} chart "
            f"({valid_labels[0]}..{valid_labels[-1]})."
        )

    rec = recommend_for_chart(chart, measurements_in, preferred_fit="regular")
    warnings = list(rec["warnings"])
    warnings.append(
        "Rule-based estimate ONLY — men's personalized ML fit predictions are not currently "
        "validated due to lack of a suitable public observed-fit men's dataset."
    )

    if rec["status"] == "insufficient_measurements":
        return {
            "department": "men",
            "model_used": "mens_chart_rule_fallback",
            "is_ml_prediction": False,
            "method": "rule_based_size_chart_estimate",
            "brand": chart["brand"],
            "category": chart["category"],
            "selected_size": sizes[size_idx]["label"],
            "recommended_size": None,
            "predicted_fit": "unknown",
            "class_probabilities": {},
            "known_product": False,
            "uncertainty": "high",
            "source_url": chart["source_url"],
            "local_shap_top_features": [],
            "dimension_deltas_in": {},
            "warnings": warnings,
            "explanation": "Provide chest, waist, or hips measurements to evaluate the selected men's size.",
        }

    # Compare user measurements against the SELECTED size's official [lo, hi] range
    sel_ranges = sizes[size_idx]["ranges_in"]
    primary_dim = CATEGORY_PRIMARY_MEASURE.get(cat_l, "chest")
    if primary_dim not in sel_ranges or measurements_in.get(primary_dim) is None:
        primary_dim = next(
            (d for d in ("chest", "waist", "hips") if d in sel_ranges and measurements_in.get(d) is not None),
            "chest",
        )

    deltas: dict[str, dict[str, Any]] = {}
    weighted_delta = 0.0
    total_w = 0.0
    for dim in ("chest", "waist", "hips"):
        val = measurements_in.get(dim)
        if val is None or dim not in sel_ranges:
            continue
        lo, hi = float(sel_ranges[dim][0]), float(sel_ranges[dim][1])
        if val > hi:
            delta = val - hi
        elif val < lo:
            delta = val - lo
        else:
            delta = 0.0
        w = 2.0 if dim == primary_dim else 1.0
        weighted_delta += w * delta
        total_w += w
        deltas[dim] = {
            "value_in": round(val, 2),
            "value_cm": to_cm(val),
            "selected_range_in": [lo, hi],
            "delta_in": round(delta, 2),
            "assessment": _fit_delta_to_label(delta),
        }

    primary_delta = deltas[primary_dim]["delta_in"] if primary_dim in deltas else (weighted_delta / max(total_w, 1e-6))
    avg_delta = weighted_delta / max(total_w, 1e-6)
    fit_label = _fit_delta_to_label(primary_delta if abs(primary_delta) >= abs(avg_delta) else avg_delta)

    # Qualitative fit-distance assessment (explicitly NOT calibrated ML probabilities!)
    explanation = (
        f"Compared measurements against {chart['brand']} men's {chart['category']} size "
        f"{sizes[size_idx]['label']} body range (primary: {primary_dim}). "
        f"Estimated fit: '{fit_label}'. Closest chart size: {rec['recommended_size']}."
    )
    if rec["recommended_size"] and rec["recommended_size"] != sizes[size_idx]["label"]:
        explanation += f" Consider size {rec['recommended_size']} instead."

    return {
        "department": "men",
        "model_used": "mens_chart_rule_fallback",
        "is_ml_prediction": False,
        "method": "rule_based_size_chart_estimate",
        "brand": chart["brand"],
        "category": chart["category"],
        "selected_size": sizes[size_idx]["label"],
        "recommended_size": rec["recommended_size"],
        "alternative_size": rec["alternative_size"],
        "predicted_fit": fit_label,
        "class_probabilities": {},
        "known_product": False,
        "uncertainty": rec["uncertainty"],
        "source_url": chart["source_url"],
        "verified_date": chart.get("verified_date"),
        "local_shap_top_features": [],
        "dimension_deltas_in": deltas,
        "warnings": warnings,
        "explanation": explanation,
    }


def _history_adjustment_for_brand(
    brand: str,
    category: str,
    rec_idx: int,
    sizes: list[dict[str, Any]],
    fit_history: list[dict[str, Any]],
) -> tuple[int, float, str | None]:
    """Return (index_shift, history_score_0_100, note) from authorized session fit history."""
    matching = [
        h
        for h in fit_history
        if str(h.get("brand", "")).strip().lower() == brand.lower()
        and str(h.get("category", "")).strip().lower() == category.lower()
    ]
    if not matching:
        # Check cross-brand directional preference only gently (never overrides chart!)
        tight_cnt = sum(1 for h in fit_history if str(h.get("actual_fit", "")).lower() in {"small", "too_tight"})
        loose_cnt = sum(1 for h in fit_history if str(h.get("actual_fit", "")).lower() in {"large", "too_loose"})
        if tight_cnt >= 2 and loose_cnt == 0:
            return 0, 62.0, "History shows you often report tight fits; consider sizing up on boundaries."
        if loose_cnt >= 2 and tight_cnt == 0:
            return 0, 62.0, "History shows you often report loose fits; consider sizing down on boundaries."
        return 0, 50.0, None

    latest = matching[0]
    hist_size = str(latest.get("size_label", "")).strip().upper()
    hist_fit = str(latest.get("actual_fit", "")).strip().lower()
    hist_idx = next((i for i, s in enumerate(sizes) if s["label"].upper() == hist_size), None)
    if hist_idx is None:
        return 0, 55.0, f"Recorded {brand} {hist_size} ({hist_fit}), outside current range."

    if hist_fit in {"small", "too_tight"} and rec_idx <= hist_idx and hist_idx + 1 < len(sizes):
        return 1, 90.0, f"Adjusted +1 size because your previous {brand} {hist_size} felt too tight."
    if hist_fit in {"large", "too_loose"} and rec_idx >= hist_idx and hist_idx - 1 >= 0:
        return -1, 90.0, f"Adjusted -1 size because your previous {brand} {hist_size} felt too loose."
    if hist_fit == "fit" and rec_idx == hist_idx:
        return 0, 98.0, f"Confirmed match with your previous well-fitting {brand} {hist_size}."
    return 0, 72.0, f"Considered previous {brand} {hist_size} ({hist_fit}) alongside current measurements."


def generate_hybrid_recommendations(
    charts_data: dict[str, Any],
    chest: float | None = None,
    waist: float | None = None,
    hips: float | None = None,
    shoulder: float | None = None,
    height: float | None = None,
    unit: str = "cm",
    gender: str = "women",
    category: str = "all",
    preferred_fit: str = "regular",
    preferred_brands: list[str] | None = None,
    existing_brand: str | None = None,
    existing_size: str | None = None,
    fit_history: list[dict[str, Any]] | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Generate ranked hybrid brand-size recommendations with transparent heuristic scoring."""
    raw_weights = {**DEFAULT_HYBRID_WEIGHTS, **(weights or {})}
    if any(w < 0 for w in raw_weights.values()) or sum(raw_weights.values()) <= 0:
        raise ValueError("Scoring weights must be non-negative with positive sum.")

    norm_pref = normalize_preferred_fit(preferred_fit)
    measurements_in = {
        "chest": to_inches(chest, unit),
        "waist": to_inches(waist, unit),
        "hips": to_inches(hips, unit),
        "shoulder": to_inches(shoulder, unit),
        "height": to_inches(height, unit),
    }
    gender_l = str(gender or "women").strip().lower()
    cat_l = str(category or "all").strip().lower()
    brand_filter = {b.strip().lower() for b in preferred_brands} if preferred_brands else None
    history = list(fit_history or [])

    all_charts = charts_data.get("charts", [])
    available_brands_all = sorted({c["brand"].lower() for c in all_charts})
    unsupported_brands = sorted(b for b in (brand_filter or set()) if b not in available_brands_all)

    candidates = [
        c
        for c in all_charts
        if c["gender"].lower() == gender_l
        and (cat_l == "all" or c["category"].lower() == cat_l)
        and (not brand_filter or c["brand"].lower() in brand_filter)
    ]

    # Select best-fitting range per (brand, gender, category) when both standard & plus exist
    grouped: dict[tuple[str, str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for chart in candidates:
        rec = recommend_for_chart(chart, measurements_in, preferred_fit=norm_pref)
        key = (chart["brand"].lower(), chart["gender"].lower(), chart["category"].lower())
        grouped.setdefault(key, []).append((chart, rec))

    ranked: list[dict[str, Any]] = []
    for group in grouped.values():
        if len(group) == 1:
            chart, rec = group[0]
        else:
            def _rr(pair: tuple[dict[str, Any], dict[str, Any]]) -> tuple[int, float, int]:
                c_obj, r_obj = pair
                ood = 1 if r_obj["status"] == "out_of_range" else 0
                dist = sum(float(d["out_of_range_distance_in"]) for d in r_obj["per_dimension_matches"].values())
                pref_std = 0 if c_obj.get("range", "standard") == "standard" else 1
                return (ood, dist, pref_std)

            chart, rec = min(group, key=_rr)

        sizes = chart["sizes"]
        if rec["status"] == "insufficient_measurements" or rec["recommended_size"] is None:
            ranked.append(
                {
                    "rank": 0,
                    "brand": chart["brand"],
                    "department": chart["gender"],
                    "category": chart["category"],
                    "range": chart.get("range", "standard"),
                    "recommended_size": None,
                    "alternative_size": None,
                    "compatibility_score": 0.0,
                    "score_type": "heuristic_compatibility_score",
                    "score_breakdown": {"chart_fit": 0.0, "coverage": 0.0, "preference": 0.0, "history": 0.0},
                    "fit_assessment": "insufficient_measurements",
                    "uncertainty": "high",
                    "verified_date": chart.get("verified_date"),
                    "verification_status": chart.get("verification_status"),
                    "source_url": chart["source_url"],
                    "international_equiv": {},
                    "evidence_sources": ["official_size_chart"],
                    "missing_measurements": [
                        d for d in ("chest", "waist", "hips") if any(d in s["ranges_in"] for s in sizes)
                    ],
                    "warnings": rec["warnings"],
                    "category_limitations": "Chart covers body measurements only; garment cut and stretch vary by style.",
                    "explanation": rec["explanation"],
                }
            )
            continue

        # Apply authorized fit history adjustment transparently
        rec_idx = next(i for i, s in enumerate(sizes) if s["label"] == rec["recommended_size"])
        alt_size = rec["alternative_size"]
        shift, hist_score, hist_note = _history_adjustment_for_brand(
            chart["brand"], chart["category"], rec_idx, sizes, history
        )
        final_idx = max(0, min(len(sizes) - 1, rec_idx + shift))
        if shift != 0:
            alt_size = sizes[rec_idx]["label"]
        final_size = sizes[final_idx]["label"]

        # 1. Chart fit score (0..100): penalize out-of-range distance, conflicts, and borderline edges
        total_ood = sum(float(d["out_of_range_distance_in"]) for d in rec["per_dimension_matches"].values())
        boundary_hits = sum(1 for d in rec["per_dimension_matches"].values() if d["is_boundary"])
        chart_fit_score = max(0.0, 100.0 - 14.0 * total_ood - 6.0 * boundary_hits)
        if rec["status"] == "conflict":
            chart_fit_score = max(0.0, chart_fit_score - 22.0)

        # 2. Coverage score (0..100)
        core_dims = [d for d in ("chest", "waist", "hips") if any(d in s["ranges_in"] for s in sizes)]
        provided_core = [d for d in core_dims if measurements_in.get(d) is not None]
        coverage_score = (len(provided_core) / max(len(core_dims), 1)) * 100.0
        missing_dims = [d for d in core_dims if d not in provided_core]

        # 3. Fit preference alignment score (0..100)
        if norm_pref == "regular":
            pref_score = 92.0 if rec["status"] == "matched" else 72.0
        elif boundary_hits > 0 or rec["status"] == "conflict":
            pref_score = 90.0  # preference actively resolved borderline/conflict
        else:
            pref_score = 84.0 if alt_size else 76.0

        # Active weights: exclude history weight if no history is supplied so scores stay comparable
        active_weights = dict(raw_weights)
        evidence_sources = ["official_size_chart", "measurement_compatibility", "preferred_fit"]
        if chart.get("verification_status") != "verified":
            chart_fit_score = max(0.0, chart_fit_score - 5.0)
        if history:
            evidence_sources.append("authorized_fit_history")
        else:
            active_weights["history"] = 0.0
            hist_score = 0.0

        # Reference comfortable brand bonus note (never blindly extrapolates unknown brands)
        ref_note = None
        if existing_brand and existing_size:
            evidence_sources.append("reference_size_context")
            if existing_brand.strip().lower() == chart["brand"].lower():
                if existing_size.strip().upper() == final_size.upper():
                    ref_note = f"Matches your reference comfortable size {existing_brand} {existing_size}."
                else:
                    ref_note = (
                        f"Reference size {existing_brand} {existing_size} differs from chart match "
                        f"{final_size}; review fit preference and garment cut."
                    )

        w_sum = sum(active_weights.values())
        compat = (
            active_weights["chart_fit"] * chart_fit_score
            + active_weights["coverage"] * coverage_score
            + active_weights["preference"] * pref_score
            + active_weights["history"] * hist_score
        ) / max(w_sum, 1e-6)
        compat = round(max(0.0, min(100.0, compat)), 1)

        if rec["status"] == "out_of_range":
            fit_assessment = "outside_chart_range"
        elif rec["status"] == "conflict":
            fit_assessment = "conflicting_measurements"
        elif boundary_hits > 0:
            fit_assessment = f"between_sizes_{norm_pref}_pick"
        else:
            fit_assessment = "strong_body_chart_match"

        expl_parts = [rec["explanation"]]
        if hist_note:
            expl_parts.append(hist_note)
        if ref_note:
            expl_parts.append(ref_note)
        expl_parts.append(
            "Compatibility score is a transparent weighted heuristic (NOT a calibrated ML probability)."
        )

        ranked.append(
            {
                "rank": 0,
                "brand": chart["brand"],
                "department": chart["gender"],
                "category": chart["category"],
                "range": chart.get("range", "standard"),
                "recommended_size": final_size,
                "alternative_size": alt_size,
                "compatibility_score": compat,
                "score_type": "heuristic_compatibility_score",
                "score_breakdown": {
                    "chart_fit": round(chart_fit_score, 1),
                    "coverage": round(coverage_score, 1),
                    "preference": round(pref_score, 1),
                    "history": round(hist_score, 1) if history else None,
                },
                "fit_assessment": fit_assessment,
                "uncertainty": rec["uncertainty"],
                "verified_date": chart.get("verified_date"),
                "verification_status": chart.get("verification_status"),
                "source_url": chart["source_url"],
                "international_equiv": rec["international_equiv"],
                "evidence_sources": evidence_sources,
                "missing_measurements": missing_dims,
                "warnings": rec["warnings"],
                "category_limitations": (
                    "Official brand body-measurement chart only; does not transfer ModCloth reviews "
                    "or women's ML labels to unrelated brands or men's items."
                ),
                "explanation": " ".join(expl_parts),
            }
        )

    # Deterministic ranking: score desc, verified first, brand asc, category asc
    ranked.sort(
        key=lambda r: (
            -float(r["compatibility_score"]),
            0 if r.get("verification_status") == "verified" else 1,
            str(r["brand"]).lower(),
            str(r["category"]).lower(),
        )
    )
    for i, item in enumerate(ranked, start=1):
        item["rank"] = i

    notes: list[str] = [
        "Scores are transparent weighted heuristics (0-100), NOT statistically calibrated ML probabilities.",
        "ModCloth women's ML predictions and review data are intentionally NOT transferred to Nike, Adidas, H&M, Uniqlo, Levi's, or men's garments.",
    ]
    if unsupported_brands:
        notes.append(f"Unsupported brand(s) omitted: {', '.join(unsupported_brands)}.")
    if not ranked:
        notes.append(
            f"No chart available for department='{gender_l}' and category='{cat_l}'. "
            "Supported: Women (tops: Nike/Adidas/H&M/Uniqlo; jeans: Levi's), Men (tops: Nike/Adidas; jeans: Levi's)."
        )

    return {
        "department": gender_l,
        "category": cat_l,
        "preferred_fit": norm_pref,
        "weights_used": {
            k: round((v / max(sum(raw_weights.values()), 1e-6)), 3) for k, v in raw_weights.items()
        },
        "personalization_mode": "session_fit_history" if history else "stateless_no_history",
        "ml_scope_note": (
            "Women's ModCloth ML predictions remain separate on Personalized Fit Prediction; "
            "men's ML is not currently validated."
        ),
        "input_measurements_in": {k: (round(v, 2) if v is not None else None) for k, v in measurements_in.items()},
        "input_measurements_cm": {k: to_cm(v) for k, v in measurements_in.items()},
        "recommendations": ranked,
        "unsupported_brands": unsupported_brands,
        "notes": notes,
    }
