"""Unit tests for cross-brand size chart recommendation & edge cases."""

from __future__ import annotations

import pytest

from fit_intel.config import settings
from fit_intel.recommender.cross_brand import (
    compare_across_brands,
    load_size_charts,
    to_cm,
    to_inches,
)


@pytest.fixture()
def charts_data():
    return load_size_charts(settings.size_charts_dir / "brands.json")


def test_unit_conversion():
    assert to_inches(25.4, "cm") == pytest.approx(10.0)
    assert to_inches(10.0, "in") == pytest.approx(10.0)
    assert to_cm(10.0) == pytest.approx(25.4)
    with pytest.raises(ValueError):
        to_inches(10.0, "meters")


def test_women_tops_cross_brand_match(charts_data):
    out = compare_across_brands(
        charts_data,
        chest=92.0,
        waist=74.0,
        hips=99.0,
        unit="cm",
        gender="women",
        category="tops",
        preferred_fit="regular",
    )
    brands = {r["brand"]: r for r in out["recommendations"]}
    assert "Nike" in brands and "Uniqlo" in brands
    assert brands["Nike"]["recommended_size"] in {"S", "M"}
    assert brands["Uniqlo"]["recommended_size"] in {"M", "L"}
    assert brands["Nike"]["source_url"].startswith("https://www.nike.com/")


def test_boundary_and_conflict_handling(charts_data):
    # Chest points to XL, waist points to S -> conflict warning & high uncertainty
    out = compare_across_brands(
        charts_data,
        chest=43.0,
        waist=27.0,
        hips=36.0,
        unit="in",
        gender="women",
        category="tops",
        preferred_brands=["Nike"],
    )
    rec = out["recommendations"][0]
    assert rec["status"] == "conflict"
    assert rec["uncertainty"] == "high"
    assert any("Conflicting" in w for w in rec["warnings"])


def test_missing_measurements_and_unsupported_brand(charts_data):
    out = compare_across_brands(
        charts_data,
        unit="cm",
        gender="women",
        category="tops",
        preferred_brands=["NonExistentBrand"],
    )
    assert "nonexistentbrand" in out["unsupported_brands"]
    assert len(out["recommendations"]) == 0

    out_empty = compare_across_brands(charts_data, unit="cm", gender="women", category="tops")
    assert all(r["status"] == "insufficient_measurements" for r in out_empty["recommendations"])


def test_out_of_range_measurement(charts_data):
    out = compare_across_brands(
        charts_data,
        waist=55.0,
        hips=65.0,
        unit="in",
        gender="women",
        category="jeans",
        preferred_brands=["Levi's"],
    )
    rec = out["recommendations"][0]
    assert rec["status"] == "out_of_range"
    assert rec["uncertainty"] == "high"
