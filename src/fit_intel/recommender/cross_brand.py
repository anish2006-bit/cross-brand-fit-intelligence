"""Cross-brand size recommendation using official size charts.

Explicitly separates rule-based/chart-based recommendations from ML model predictions.
Never fabricates confidence percentages. Handles units, gender, international sizing,
missing/boundary/conflicting measurements, unsupported brands, and OOD inputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CM_PER_INCH = 2.54

# Standard approximate international women's/men's apparel size mapping (alpha -> US/UK/EU)
INTL_SIZE_MAP: dict[str, dict[str, dict[str, str]]] = {
    "women": {
        "2XS": {"US": "00-0", "UK": "2-4", "EU": "30-32"},
        "XXS": {"US": "00-0", "UK": "2-4", "EU": "30-32"},
        "XS": {"US": "0-2", "UK": "4-6", "EU": "32-34"},
        "S": {"US": "4-6", "UK": "8-10", "EU": "36-38"},
        "M": {"US": "8-10", "UK": "12-14", "EU": "40-42"},
        "L": {"US": "12-14", "UK": "16-18", "EU": "44-46"},
        "XL": {"US": "16-18", "UK": "20-22", "EU": "48-50"},
        "XXL": {"US": "20-22", "UK": "24-26", "EU": "52-54"},
        "0X": {"US": "12W-14W", "UK": "16-18", "EU": "44-46"},
        "1X": {"US": "16W-18W", "UK": "20-22", "EU": "48-50"},
        "2X": {"US": "20W-22W", "UK": "24-26", "EU": "52-54"},
        "3X": {"US": "24W-26W", "UK": "28-30", "EU": "56-58"},
        "4X": {"US": "28W-30W", "UK": "32-34", "EU": "60-62"},
    },
    "men": {
        "XXS": {"US": "30-32", "UK": "30-32", "EU": "40-42"},
        "XS": {"US": "32-34", "UK": "32-34", "EU": "42-44"},
        "S": {"US": "36", "UK": "36", "EU": "46"},
        "M": {"US": "38-40", "UK": "38-40", "EU": "48-50"},
        "L": {"US": "42", "UK": "42", "EU": "52"},
        "XL": {"US": "44-46", "UK": "44-46", "EU": "54-56"},
        "2XL": {"US": "48-50", "UK": "48-50", "EU": "58-60"},
        "3XL": {"US": "52-54", "UK": "52-54", "EU": "62-64"},
        "4XL": {"US": "56-58", "UK": "56-58", "EU": "66-68"},
    },
}

# Measurement priority per clothing category (aligns with brand guidance)
CATEGORY_PRIMARY_MEASURE: dict[str, str] = {
    "tops": "chest",
    "dresses": "chest",
    "outerwear": "chest",
    "bottoms": "waist",
    "jeans": "waist",
}


def to_inches(value: float | None, unit: str) -> float | None:
    if value is None:
        return None
    u = unit.strip().lower()
    if u in {"in", "inch", "inches"}:
        return float(value)
    if u in {"cm", "centimeter", "centimeters"}:
        return round(float(value) / CM_PER_INCH, 10)
    raise ValueError(f"Unsupported unit: {unit!r}. Use 'cm' or 'in'.")


def to_cm(value_in: float | None) -> float | None:
    if value_in is None:
        return None
    return round(value_in * CM_PER_INCH, 1)


def load_size_charts(charts_path: Path) -> dict[str, Any]:
    with charts_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _range_distance(val: float, lo: float, hi: float) -> float:
    """0 if inside [lo, hi], else signed distance outside (negative=below, positive=above)."""
    if val < lo:
        return val - lo
    if val > hi:
        return val - hi
    return 0.0


def recommend_for_chart(
    chart: dict[str, Any],
    measurements_in: dict[str, float | None],
    preferred_fit: str = "regular",
) -> dict[str, Any]:
    """Recommend size from a single brand chart with full explanations & uncertainty."""
    brand = chart["brand"]
    gender = chart["gender"]
    category = chart["category"]
    measurement_type = chart["measurement_type"]  # "body" or "garment"
    sizes = chart["sizes"]
    source_url = chart["source_url"]
    region = chart.get("region", "US")
    size_range = chart.get("range", "standard")
    verified_date = chart.get("verified_date")
    verification_status = chart.get("verification_status", "unconfirmed")

    warnings: list[str] = []
    if verification_status != "verified":
        warnings.append(
            f"{brand} chart verification status is '{verification_status}'; confirm on the official brand page before ordering."
        )
    if measurement_type == "garment":
        warnings.append(
            "This chart lists finished GARMENT measurements, not body measurements. "
            "Allow ease for comfort and movement."
        )
    # Flag physiologically unusual / likely swapped body measurements
    if measurements_in.get("waist") is not None and measurements_in.get("hips") is not None:
        if float(measurements_in["waist"]) > float(measurements_in["hips"]) + 6.0:
            warnings.append(
                "Waist exceeds hips by more than 6 in — double-check that waist and hip values are not swapped."
            )
    if measurements_in.get("chest") is not None and measurements_in.get("waist") is not None:
        if float(measurements_in["waist"]) > float(measurements_in["chest"]) + 10.0:
            warnings.append(
                "Waist exceeds chest/bust by more than 10 in — double-check input measurements."
            )
    # Nike Men's tall length hint
    if (
        brand == "Nike"
        and gender == "men"
        and category == "tops"
        and measurements_in.get("height") is not None
        and float(measurements_in["height"]) > 72.0
    ):
        warnings.append(
            "Height exceeds 72 in (6'0\"); Nike recommends Tall sizing (~1.75 in longer torso) for heights 72-77 in."
        )

    # Identify supported measurements in this chart
    available_dims = []
    for dim in ["chest", "waist", "hips", "shoulder", "height"]:
        if len({tuple(s["ranges_in"][dim]) for s in sizes if dim in s["ranges_in"]}) > 1:
            available_dims.append(dim)

    provided_dims = [d for d in available_dims if measurements_in.get(d) is not None]
    missing_dims = [d for d in available_dims if measurements_in.get(d) is None and d in {"chest", "waist", "hips"}]

    if not provided_dims:
        return {
            "brand": brand,
            "gender": gender,
            "category": category,
            "range": size_range,
            "region": region,
            "measurement_type": measurement_type,
            "source_url": source_url,
            "verified_date": verified_date,
            "verification_status": verification_status,
            "recommended_size": None,
            "alternative_size": None,
            "international_equiv": {},
            "uncertainty": "high",
            "status": "insufficient_measurements",
            "per_dimension_matches": {},
            "warnings": warnings + [f"Provide at least one of {available_dims} to match against {brand}."],
            "explanation": f"Cannot recommend a {brand} size without measurements in {available_dims}.",
            "method": "brand_size_chart_rule",
        }

    if missing_dims:
        warnings.append(f"Missing measurement(s) for {brand} chart: {', '.join(missing_dims)}.")

    # Match each provided dimension to best size label
    primary_dim = CATEGORY_PRIMARY_MEASURE.get(category, provided_dims[0])
    if primary_dim not in provided_dims:
        primary_dim = provided_dims[0]

    per_dim: dict[str, dict[str, Any]] = {}
    dim_size_indices: dict[str, int] = {}
    boundary_flags: list[str] = []
    ood_flags: list[str] = []

    for dim in provided_dims:
        val = float(measurements_in[dim])  # type: ignore[arg-type]
        dim_rows = [(i, s["label"], s["ranges_in"][dim]) for i, s in enumerate(sizes) if dim in s["ranges_in"]]
        if not dim_rows:
            continue

        min_lo = min(r[2][0] for r in dim_rows)
        max_hi = max(r[2][1] for r in dim_rows)
        if val < min_lo or val > max_hi:
            ood_flags.append(f"{dim} ({val:.1f} in / {to_cm(val):.1f} cm) is outside chart range [{min_lo}-{max_hi} in].")

        # Score each size by distance outside interval, then distance to midpoint
        best_idx, best_label, best_rng, best_abs_dist, best_mid_dist = None, None, None, 1e9, 1e9
        exact_matches: list[tuple[int, str]] = []
        for idx, label, rng in dim_rows:
            lo, hi = float(rng[0]), float(rng[1])
            d_out = abs(_range_distance(val, lo, hi))
            mid = 0.5 * (lo + hi)
            d_mid = abs(val - mid)
            if d_out == 0.0:
                exact_matches.append((idx, label))
            if (d_out < best_abs_dist) or (d_out == best_abs_dist and d_mid < best_mid_dist):
                best_idx, best_label, best_rng, best_abs_dist, best_mid_dist = idx, label, rng, d_out, d_mid

        if len(exact_matches) > 1 and preferred_fit in {"tight", "loose"}:
            best_idx, best_label = exact_matches[-1 if preferred_fit == "loose" else 0]
            best_rng = sizes[best_idx]["ranges_in"][dim]

        # Boundary detection: within 0.35 in of edge or matches 2 adjacent sizes
        assert best_idx is not None and best_label is not None and best_rng is not None
        lo, hi = float(best_rng[0]), float(best_rng[1])
        is_boundary = len(exact_matches) > 1 or min(abs(val - lo), abs(val - hi)) <= 0.35
        if is_boundary:
            boundary_flags.append(f"{dim} ({val:.1f} in) is near a size boundary ({best_label}: {lo}-{hi} in).")

        dim_size_indices[dim] = best_idx
        per_dim[dim] = {
            "value_in": round(val, 2),
            "value_cm": to_cm(val),
            "matched_size": best_label,
            "chart_range_in": [lo, hi],
            "chart_range_cm": [to_cm(lo), to_cm(hi)],
            "out_of_range_distance_in": round(best_abs_dist, 2),
            "is_boundary": is_boundary,
        }

    # Combine dimensions using weighted index (primary gets extra weight)
    weighted_sum = 0.0
    total_weight = 0.0
    for dim, idx in dim_size_indices.items():
        w = 2.0 if dim == primary_dim else (1.2 if dim in {"chest", "waist", "hips"} else 0.3)
        weighted_sum += w * idx
        total_weight += w
    base_idx_float = weighted_sum / max(total_weight, 1e-6)
    base_idx = int(round(base_idx_float))

    # Detect conflicts across core body dimensions (chest, waist, hips)
    core_indices = [dim_size_indices[d] for d in ["chest", "waist", "hips"] if d in dim_size_indices]
    spread = (max(core_indices) - min(core_indices)) if len(core_indices) >= 2 else 0
    if spread >= 2:
        warnings.append(
            f"Conflicting body measurements: core dimensions span {spread} sizes. "
            f"Prioritizing {primary_dim} per brand guidance."
        )
        base_idx = dim_size_indices[primary_dim]
    elif spread == 1:
        warnings.append(
            "Measurements sit across two adjacent sizes; see alternative size based on fit preference."
        )

    # Apply preferred fit adjustment ONLY when borderline / conflicting / explicitly requested
    fit_pref = preferred_fit.strip().lower()
    alt_idx: int | None = None
    final_idx = max(0, min(len(sizes) - 1, base_idx))

    if fit_pref in {"tight", "slim", "fitted"}:
        if boundary_flags or spread >= 1:
            final_idx = max(0, min(len(sizes) - 1, min(core_indices) if core_indices else base_idx))
            alt_idx = min(len(sizes) - 1, final_idx + 1) if final_idx + 1 < len(sizes) else None
        else:
            alt_idx = final_idx - 1 if final_idx > 0 else None
    elif fit_pref in {"loose", "relaxed", "oversized"}:
        if boundary_flags or spread >= 1:
            final_idx = max(0, min(len(sizes) - 1, max(core_indices) if core_indices else base_idx))
            alt_idx = max(0, final_idx - 1) if final_idx > 0 else None
        else:
            alt_idx = min(len(sizes) - 1, final_idx + 1) if final_idx + 1 < len(sizes) else None
    else:  # regular
        if spread >= 1 and core_indices:
            other = max(core_indices) if final_idx == min(core_indices) else min(core_indices)
            if other != final_idx:
                alt_idx = other
        elif boundary_flags:
            if final_idx + 1 < len(sizes):
                alt_idx = final_idx + 1

    if spread >= 2:
        final_idx, alt_idx = base_idx, None
    elif spread == 0 and per_dim[primary_dim]["is_boundary"]:
        lo, hi = per_dim[primary_dim]["chart_range_in"]
        direction = -1 if measurements_in[primary_dim] < (lo + hi) / 2 else 1
        neighbor = final_idx + direction
        alt_idx = neighbor if 0 <= neighbor < len(sizes) else None

    warnings.extend(boundary_flags)
    warnings.extend(ood_flags)

    # Qualitative uncertainty (explicitly NOT an arbitrary percentage!)
    if ood_flags or spread >= 2:
        uncertainty = "high"
    elif boundary_flags or spread == 1 or missing_dims:
        uncertainty = "moderate"
    else:
        uncertainty = "low"

    rec_label = sizes[final_idx]["label"]
    alt_label = sizes[alt_idx]["label"] if alt_idx is not None and alt_idx != final_idx else None
    intl_equiv = INTL_SIZE_MAP.get(gender, {}).get(rec_label, {})

    explanation_parts = [
        f"Matched using {brand} {gender} {category} {measurement_type} chart (primary dimension: {primary_dim})."
    ]
    if fit_pref != "regular":
        explanation_parts.append(f"Fit preference '{fit_pref}' applied when resolving borderline/adjacent matches.")
    if alt_label:
        explanation_parts.append(f"Alternative size to consider: {alt_label}.")
    explanation_parts.append("Note: Rule-based chart match is independent of the ModCloth ML fit model.")

    return {
        "brand": brand,
        "gender": gender,
        "category": category,
        "range": size_range,
        "region": region,
        "measurement_type": measurement_type,
        "source_url": source_url,
        "verified_date": verified_date,
        "verification_status": verification_status,
        "recommended_size": rec_label,
        "alternative_size": alt_label,
        "international_equiv": intl_equiv,
        "uncertainty": uncertainty,
        "status": "out_of_range" if ood_flags else ("conflict" if spread >= 2 else "matched"),
        "per_dimension_matches": per_dim,
        "warnings": warnings,
        "explanation": " ".join(explanation_parts),
        "method": "brand_size_chart_rule",
    }


def compare_across_brands(
    charts_data: dict[str, Any],
    chest: float | None = None,
    waist: float | None = None,
    hips: float | None = None,
    shoulder: float | None = None,
    height: float | None = None,
    unit: str = "cm",
    gender: str = "women",
    category: str = "tops",
    preferred_fit: str = "regular",
    preferred_brands: list[str] | None = None,
    existing_brand: str | None = None,
    existing_size: str | None = None,
) -> dict[str, Any]:
    """Compare recommended sizes across all matching brand charts."""
    measurements_in = {
        "chest": to_inches(chest, unit),
        "waist": to_inches(waist, unit),
        "hips": to_inches(hips, unit),
        "shoulder": to_inches(shoulder, unit),
        "height": to_inches(height, unit),
    }

    gender_l = gender.strip().lower()
    category_l = category.strip().lower()
    brand_filter = {b.strip().lower() for b in preferred_brands} if preferred_brands else None

    charts = charts_data.get("charts", [])
    matched_charts = []
    unsupported_brands: list[str] = []

    available_brands_all = sorted({c["brand"].lower() for c in charts})
    if brand_filter:
        unsupported_brands = sorted(b for b in brand_filter if b not in available_brands_all)

    for c in charts:
        if c["gender"].lower() != gender_l:
            continue
        if category_l != "all" and c["category"].lower() != category_l:
            continue
        if brand_filter and c["brand"].lower() not in brand_filter:
            continue
        matched_charts.append(c)

    # Note any fallback if brand exists for another category
    raw_results = [recommend_for_chart(c, measurements_in, preferred_fit=preferred_fit) for c in matched_charts]

    # When a brand/gender/category has multiple ranges (e.g., standard + plus), select the best-fitting range
    # so shoppers aren't shown an irrelevant out-of-range chart alongside their actual match.
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for rec in raw_results:
        key = (rec["brand"].lower(), rec["gender"].lower(), rec["category"].lower())
        grouped.setdefault(key, []).append(rec)

    results: list[dict[str, Any]] = []
    for group in grouped.values():
        if len(group) == 1:
            results.append(group[0])
        else:
            def _range_rank(rec: dict[str, Any]) -> tuple[int, float, int]:
                ood_penalty = 1 if rec["status"] == "out_of_range" else 0
                total_ood_dist = sum(
                    float(d["out_of_range_distance_in"])
                    for d in rec["per_dimension_matches"].values()
                )
                prefer_standard = 0 if rec.get("range", "standard") == "standard" else 1
                return (ood_penalty, total_ood_dist, prefer_standard)

            results.append(min(group, key=_range_rank))

    # Surface existing reference size comparison note clearly without blindly extrapolating
    notes = ["Check brand sources before ordering. International equivalents are approximate."]
    if unsupported_brands:
        notes.append(f"Unsupported brand(s) requested (no chart loaded): {', '.join(unsupported_brands)}.")
    if existing_brand and existing_size:
        ref_match = next(
            (r for r in results if r["brand"].lower() == existing_brand.strip().lower()),
            None,
        )
        if ref_match and ref_match["recommended_size"]:
            if ref_match["recommended_size"].lower() != existing_size.strip().lower():
                notes.append(
                    f"Reference size {existing_brand} {existing_size} differs from chart match "
                    f"{ref_match['recommended_size']} for the provided measurements; consider fit preference "
                    "or verify your measurements."
                )
            else:
                notes.append(
                    f"Reference size {existing_brand} {existing_size} matches the {ref_match['brand']} chart for these measurements."
                )
        else:
            notes.append(
                f"Recorded comfortable reference size: {existing_brand} {existing_size}. "
                "Use body measurements for cross-brand comparison; chart rules do not blindly extrapolate unknown brand sizing."
            )
    if not results:
        alt_cats = sorted(
            {
                f"{c['brand']} ({c['gender']} {c['category']})"
                for c in charts
                if (not brand_filter or c["brand"].lower() in brand_filter)
            }
        )
        hint = f" Available charts: {', '.join(alt_cats[:6])}." if alt_cats else ""
        notes.append(
            f"No size chart found for gender='{gender}' and category='{category}'.{hint}"
        )

    return {
        "input_measurements_in": {k: (round(v, 2) if v is not None else None) for k, v in measurements_in.items()},
        "input_measurements_cm": {k: to_cm(v) for k, v in measurements_in.items()},
        "unit_received": unit,
        "gender": gender_l,
        "category": category_l,
        "preferred_fit": preferred_fit.strip().lower(),
        "recommendations": results,
        "unsupported_brands": unsupported_brands,
        "notes": notes,
        "data_source_disclaimer": (
            "All recommendations come from local chart snapshots with source URLs. "
            "They are kept separate from the ModCloth ML fit classifier because ModCloth data "
            "does not contain third-party brand labels."
        ),
    }
