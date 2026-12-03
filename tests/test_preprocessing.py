"""Unit tests for SAS-aligned preprocessing transformations."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from config import (
    LAT_MAX,
    LAT_MEDIAN,
    LAT_MIN,
    LON_MAX,
    LON_MEDIAN,
    LON_MIN,
    SAS_INPUT_FEATURES,
    YEAR_MAX,
    YEAR_MIN,
)
from utils.preprocessing import (
    ZipMappingUnavailableError,
    build_mas_payload,
    calculate_historical_risk,
    encode_month_cos,
    load_zip_frequency_mapping,
    min_max_normalize,
    preprocess_inspection_input,
)
from utils.validation import RawInspectionInput

SAMPLE_ZIP_MAPPING = {"10025": 0.0145, "11211": 0.0210}


def test_min_max_normalization_exact_bounds() -> None:
    assert min_max_normalize(LAT_MIN, LAT_MIN, LAT_MAX) == pytest.approx(0.0)
    assert min_max_normalize(LAT_MAX, LAT_MIN, LAT_MAX) == pytest.approx(1.0)
    assert min_max_normalize(LON_MIN, LON_MIN, LON_MAX) == pytest.approx(0.0)
    assert min_max_normalize(LON_MAX, LON_MIN, LON_MAX) == pytest.approx(1.0)
    assert min_max_normalize(YEAR_MIN, YEAR_MIN, YEAR_MAX) == pytest.approx(0.0)
    assert min_max_normalize(YEAR_MAX, YEAR_MIN, YEAR_MAX) == pytest.approx(1.0)


def test_future_year_not_clipped_to_one() -> None:
    year_2026_norm = min_max_normalize(2026, YEAR_MIN, YEAR_MAX)
    expected = (2026 - 2009) / (2016 - 2009)
    assert year_2026_norm == pytest.approx(expected)
    assert year_2026_norm > 1.0


@pytest.mark.parametrize(
    "month,expected",
    [
        (1, 1.0),
        (4, 0.0),
        (7, -1.0),
        (10, 0.0),
        (3, 0.5),
    ],
)
def test_month_cyclical_cosine_encoding(month: int, expected: float) -> None:
    assert encode_month_cos(month) == pytest.approx(expected, abs=1e-12)


def test_month_cyclical_encoding_rejects_invalid_month() -> None:
    with pytest.raises(ValueError):
        encode_month_cos(13)
    with pytest.raises(ValueError):
        encode_month_cos(0)


def test_historical_risk_calculation() -> None:
    assert calculate_historical_risk(0, 0) == 0.0
    assert calculate_historical_risk(2, 5) == pytest.approx(0.4)
    assert calculate_historical_risk(3, 3) == pytest.approx(1.0)

    with pytest.raises(ValueError):
        calculate_historical_risk(4, 3)
    with pytest.raises(ValueError):
        calculate_historical_risk(-1, 3)


def test_preprocess_full_feature_vector_and_order() -> None:
    raw = RawInspectionInput(
        borough="Brooklyn",
        zip_code="11211",
        latitude=None,
        longitude=None,
        inspection_date=date(2026, 7, 15),
        property_prev_count=0,
        property_prev_rat_cases=0,
        previous_result=-1,
        days_since_last_inspection=0.0,
    )
    features, validation = preprocess_inspection_input(
        raw, zip_mapping=SAMPLE_ZIP_MAPPING
    )

    assert validation.is_valid
    assert list(features.keys()) == SAS_INPUT_FEATURES
    assert features["borough_brooklyn"] == 1.0
    assert features["borough_manhattan"] == 0.0
    assert features["days_since_last_inspection"] == 0.0
    assert features["previous_result"] == -1.0
    assert features["property_hist_risk"] == 0.0
    assert features["latitude_norm"] == pytest.approx(
        (LAT_MEDIAN - LAT_MIN) / (LAT_MAX - LAT_MIN)
    )
    assert features["longitude_norm"] == pytest.approx(
        (LON_MEDIAN - LON_MIN) / (LON_MAX - LON_MIN)
    )
    assert features["month_cos"] == pytest.approx(-1.0, abs=1e-12)
    assert features["year_norm"] == pytest.approx((2026 - 2009) / 7.0)
    assert features["zip_freq_enc"] == pytest.approx(0.0210)

    payload = build_mas_payload(features)
    assert [item["name"] for item in payload["inputs"]] == SAS_INPUT_FEATURES


def test_preprocess_raises_when_zip_mapping_unavailable() -> None:
    raw = RawInspectionInput(
        borough="Manhattan",
        zip_code="10025",
        latitude=40.7880407,
        longitude=-73.9320573,
        inspection_date=date(2019, 1, 1),
        property_prev_count=0,
        property_prev_rat_cases=0,
        previous_result=-1,
        days_since_last_inspection=0.0,
    )
    with pytest.raises(ZipMappingUnavailableError):
        preprocess_inspection_input(raw, zip_mapping=None)


def test_load_zip_frequency_mapping_json_and_csv(tmp_path: Path) -> None:
    json_file = tmp_path / "zip_freq_mapping.json"
    json_file.write_text(json.dumps({"10001": 0.0123}), encoding="utf-8")
    loaded_json = load_zip_frequency_mapping(
        json_path=json_file, csv_path=tmp_path / "missing.csv"
    )
    assert loaded_json == {"10001": pytest.approx(0.0123)}

    csv_file = tmp_path / "zip_freq_mapping.csv"
    csv_file.write_text("zip_code,zip_freq_enc\n11201,0.0321\n", encoding="utf-8")
    loaded_csv = load_zip_frequency_mapping(
        json_path=tmp_path / "missing.json", csv_path=csv_file
    )
    assert loaded_csv == {"11201": pytest.approx(0.0321)}

    assert (
        load_zip_frequency_mapping(
            json_path=tmp_path / "none.json", csv_path=tmp_path / "none.csv"
        )
        is None
    )
