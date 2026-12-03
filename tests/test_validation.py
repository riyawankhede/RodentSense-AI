"""Unit tests for RodentSense AI input and historical risk validation."""

from __future__ import annotations

import math
from datetime import date

import pytest

from utils.validation import (
    RawInspectionInput,
    validate_historical_risk,
    validate_raw_input,
)

SAMPLE_ZIP_MAPPING = {"10025": 0.0145, "11211": 0.0210}


def _make_valid_input(**overrides) -> RawInspectionInput:
    defaults = dict(
        borough="Manhattan",
        zip_code="10025",
        latitude=40.7880407,
        longitude=-73.9320573,
        inspection_date=date(2019, 5, 10),
        property_prev_count=4,
        property_prev_rat_cases=1,
        previous_result=1,
        days_since_last_inspection=30.0,
        zip_freq_enc=None,
    )
    defaults.update(overrides)
    return RawInspectionInput(**defaults)


def test_valid_input_passes() -> None:
    result = validate_raw_input(_make_valid_input(), zip_mapping=SAMPLE_ZIP_MAPPING)
    assert result.is_valid
    assert result.errors == []


def test_valid_zero_history_passes() -> None:
    raw = _make_valid_input(
        property_prev_count=0,
        property_prev_rat_cases=0,
        previous_result=-1,
        days_since_last_inspection=0.0,
    )
    result = validate_raw_input(raw, zip_mapping=SAMPLE_ZIP_MAPPING)
    assert result.is_valid


@pytest.mark.parametrize(
    "field,value",
    [
        ("borough", None),
        ("borough", "   "),
        ("inspection_date", None),
        ("property_prev_count", None),
        ("property_prev_rat_cases", None),
        ("previous_result", None),
        ("days_since_last_inspection", None),
        ("zip_code", None),
    ],
)
def test_missing_required_values_fail(field: str, value) -> None:
    raw = _make_valid_input(**{field: value})
    result = validate_raw_input(raw, zip_mapping=SAMPLE_ZIP_MAPPING)
    assert not result.is_valid
    assert any(err.field == field for err in result.errors)


def test_missing_coordinates_produce_imputation_warnings() -> None:
    raw = _make_valid_input(latitude=None, longitude=None)
    result = validate_raw_input(raw, zip_mapping=SAMPLE_ZIP_MAPPING)
    assert result.is_valid
    warning_codes = {w.code for w in result.warnings}
    assert "imputed_latitude" in warning_codes
    assert "imputed_longitude" in warning_codes


@pytest.mark.parametrize(
    "lat,lon",
    [
        (0.0, 0.0),
        (51.5074, -0.1278),
        (95.0, -73.95),
        (40.75, -190.0),
        (math.nan, -73.95),
        (40.75, math.inf),
        (39.5, -73.95),
        (40.75, -75.0),
    ],
)
def test_invalid_latitude_and_longitude_rejected(lat: float, lon: float) -> None:
    raw = _make_valid_input(latitude=lat, longitude=lon)
    result = validate_raw_input(raw, zip_mapping=SAMPLE_ZIP_MAPPING)
    assert not result.is_valid
    assert any(err.field in ("latitude", "longitude") for err in result.errors)


@pytest.mark.parametrize(
    "overrides",
    [
        {"property_prev_count": -1},
        {"property_prev_rat_cases": -2},
        {"days_since_last_inspection": -5.0},
    ],
)
def test_negative_counts_and_days_rejected(overrides: dict) -> None:
    raw = _make_valid_input(**overrides)
    result = validate_raw_input(raw, zip_mapping=SAMPLE_ZIP_MAPPING)
    assert not result.is_valid


def test_prev_rat_cases_greater_than_prev_count_rejected() -> None:
    raw = _make_valid_input(property_prev_count=2, property_prev_rat_cases=3)
    result = validate_raw_input(raw, zip_mapping=SAMPLE_ZIP_MAPPING)
    assert not result.is_valid
    assert result.has_error_code("inconsistent_history")


@pytest.mark.parametrize(
    "overrides",
    [
        {"property_prev_count": 0, "property_prev_rat_cases": 0, "previous_result": 0, "days_since_last_inspection": 0},
        {"property_prev_count": 0, "property_prev_rat_cases": 0, "previous_result": -1, "days_since_last_inspection": 12},
        {"property_prev_count": 3, "property_prev_rat_cases": 1, "previous_result": -1, "days_since_last_inspection": 10},
        {"property_prev_count": 3, "property_prev_rat_cases": 0, "previous_result": 1, "days_since_last_inspection": 10},
        {"property_prev_count": 2, "property_prev_rat_cases": 2, "previous_result": 0, "days_since_last_inspection": 10},
    ],
)
def test_inconsistent_historical_records_rejected(overrides: dict) -> None:
    raw = _make_valid_input(**overrides)
    result = validate_raw_input(raw, zip_mapping=SAMPLE_ZIP_MAPPING)
    assert not result.is_valid
    assert result.has_error_code("inconsistent_history")


@pytest.mark.parametrize("bad_risk", [-0.01, 1.01, math.nan, math.inf, None, True, "0.5"])
def test_invalid_historical_risk_rejected(bad_risk) -> None:
    res = validate_historical_risk(bad_risk)
    assert not res.is_valid


@pytest.mark.parametrize("good_risk", [0.0, 0.25, 0.5, 1.0])
def test_valid_historical_risk_passes(good_risk: float) -> None:
    res = validate_historical_risk(good_risk)
    assert res.is_valid


def test_future_year_triggers_extrapolation_warning() -> None:
    raw = _make_valid_input(inspection_date=date(2026, 6, 1))
    result = validate_raw_input(raw, zip_mapping=SAMPLE_ZIP_MAPPING)
    assert result.is_valid
    assert any(w.code == "temporal_extrapolation" for w in result.warnings)


def test_missing_zip_mapping_artifact_flagged() -> None:
    raw = _make_valid_input(zip_freq_enc=None)
    result = validate_raw_input(raw, zip_mapping=None)
    assert not result.is_valid
    assert result.has_error_code("zip_mapping_unavailable")
