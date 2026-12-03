"""Reusable SAS-aligned preprocessing module for RodentSense AI.

Converts user-friendly NYC inspection inputs into the exact 12 ordered numeric
features required by the published SAS Viya MAS module `rodentsense_ai_gb_v1`.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from config import (
    LAT_MAX,
    LAT_MEDIAN,
    LAT_MIN,
    LON_MAX,
    LON_MEDIAN,
    LON_MIN,
    OPERATIONAL_THRESHOLD,
    SAS_INPUT_FEATURES,
    YEAR_MAX,
    YEAR_MIN,
    ZIP_FREQ_MAPPING_CSV,
    ZIP_FREQ_MAPPING_JSON,
)
from utils.validation import (
    RawInspectionInput,
    ValidationResult,
    normalize_borough,
    parse_inspection_date,
    validate_raw_input,
)


class InputValidationError(ValueError):
    """Raised when user inputs fail validation prior to preprocessing."""

    def __init__(self, message: str, validation: ValidationResult) -> None:
        super().__init__(message)
        self.validation = validation


class ZipMappingUnavailableError(FileNotFoundError):
    """Raised when the official SAS training ZIP frequency mapping is missing."""


def min_max_normalize(value: float, min_val: float, max_val: float) -> float:
    """Apply min-max normalization using training constants without clipping."""
    if max_val == min_val:
        raise ValueError("min_val and max_val must be distinct.")
    return (float(value) - float(min_val)) / (float(max_val) - float(min_val))


def encode_month_cos(month: int) -> float:
    """Compute cyclical cosine encoding: cos(2 * pi * (month - 1) / 12)."""
    if not isinstance(month, int) or isinstance(month, bool) or not (1 <= month <= 12):
        raise ValueError(f"Month must be an integer between 1 and 12; got {month!r}.")
    return math.cos(2.0 * math.pi * (month - 1) / 12.0)


def calculate_historical_risk(prev_rat_cases: int, prev_count: int) -> float:
    """Compute historical property risk: property_prev_rat_cases / property_prev_count.

    Returns 0.0 when no previous inspections exist (property_prev_count == 0).
    """
    if isinstance(prev_count, bool) or not isinstance(prev_count, int) or prev_count < 0:
        raise ValueError("property_prev_count must be a non-negative integer.")
    if (
        isinstance(prev_rat_cases, bool)
        or not isinstance(prev_rat_cases, int)
        or prev_rat_cases < 0
    ):
        raise ValueError("property_prev_rat_cases must be a non-negative integer.")
    if prev_rat_cases > prev_count:
        raise ValueError(
            "property_prev_rat_cases cannot exceed property_prev_count."
        )
    if prev_count == 0:
        return 0.0
    return float(prev_rat_cases) / float(prev_count)


def load_zip_frequency_mapping(
    json_path: Path = ZIP_FREQ_MAPPING_JSON,
    csv_path: Path = ZIP_FREQ_MAPPING_CSV,
) -> dict[str, float] | None:
    """Load the official exported SAS training ZIP frequency mapping if available.

    Returns None when neither JSON nor CSV export exists. Never fabricates data.
    """
    if json_path.is_file():
        with json_path.open("r", encoding="utf-8") as fh:
            raw_data = json.load(fh)
        if not isinstance(raw_data, dict):
            raise ValueError("ZIP frequency JSON mapping must be a JSON object.")
        return {str(k).strip(): float(v) for k, v in raw_data.items()}

    if csv_path.is_file():
        mapping: dict[str, float] = {}
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                zip_key = (
                    row.get("zip_code")
                    or row.get("ZIP_CODE")
                    or row.get("zip")
                    or row.get("ZIP")
                )
                freq_val = (
                    row.get("zip_freq_enc")
                    or row.get("ZIP_FREQ_ENC")
                    or row.get("frequency")
                )
                if zip_key is not None and freq_val is not None:
                    mapping[str(zip_key).strip()] = float(freq_val)
        return mapping if mapping else None

    return None


def preprocess_inspection_input(
    raw: RawInspectionInput,
    zip_mapping: dict[str, float] | None = None,
) -> tuple[dict[str, float], ValidationResult]:
    """Validate and transform user-friendly input into the 12 SAS MAS features.

    Note:
    - Future years are intentionally NOT clipped to 1.0.
    - Missing latitude/longitude values are imputed using SAS training medians.
    - ZIP frequency encoding requires the official SAS training mapping (or an
      explicitly supplied verified SAS `zip_freq_enc` value).
    """
    validation = validate_raw_input(raw, zip_mapping=zip_mapping)
    if not validation.is_valid:
        if validation.has_error_code("zip_mapping_unavailable") and len(
            validation.errors
        ) == 1:
            raise ZipMappingUnavailableError(validation.errors[0].message)
        summary = "; ".join(f"{e.field}: {e.message}" for e in validation.errors)
        raise InputValidationError(summary, validation=validation)

    borough = normalize_borough(raw.borough)
    parsed_date = parse_inspection_date(raw.inspection_date)
    assert borough is not None and parsed_date is not None
    assert raw.property_prev_count is not None
    assert raw.property_prev_rat_cases is not None
    assert raw.previous_result is not None
    assert raw.days_since_last_inspection is not None

    lat = float(LAT_MEDIAN if raw.latitude is None else raw.latitude)
    lon = float(LON_MEDIAN if raw.longitude is None else raw.longitude)

    prev_count = int(raw.property_prev_count)
    prev_rat_cases = int(raw.property_prev_rat_cases)

    if prev_count == 0:
        prev_result = -1.0
        days_since = 0.0
        hist_risk = 0.0
    else:
        prev_result = float(raw.previous_result)
        days_since = float(raw.days_since_last_inspection)
        hist_risk = calculate_historical_risk(prev_rat_cases, prev_count)

    if raw.zip_freq_enc is not None:
        zip_freq = float(raw.zip_freq_enc)
    else:
        assert zip_mapping is not None and raw.zip_code is not None
        zip_freq = float(zip_mapping[str(raw.zip_code).strip()])

    features: dict[str, float] = {
        "borough_brooklyn": 1.0 if borough == "Brooklyn" else 0.0,
        "borough_manhattan": 1.0 if borough == "Manhattan" else 0.0,
        "days_since_last_inspection": days_since,
        "latitude_norm": min_max_normalize(lat, LAT_MIN, LAT_MAX),
        "longitude_norm": min_max_normalize(lon, LON_MIN, LON_MAX),
        "month_cos": encode_month_cos(parsed_date.month),
        "previous_result": prev_result,
        "property_hist_risk": hist_risk,
        "property_prev_count": float(prev_count),
        "property_prev_rat_cases": float(prev_rat_cases),
        "year_norm": min_max_normalize(parsed_date.year, YEAR_MIN, YEAR_MAX),
        "zip_freq_enc": zip_freq,
    }

    ordered_features = {key: features[key] for key in SAS_INPUT_FEATURES}
    return ordered_features, validation


def build_mas_payload(features: dict[str, float]) -> dict[str, list[dict[str, Any]]]:
    """Construct the exact SAS MAS `/steps/score` JSON request payload."""
    missing = [name for name in SAS_INPUT_FEATURES if name not in features]
    if missing:
        raise ValueError(f"Missing required SAS MAS input features: {missing}")

    inputs_payload: list[dict[str, Any]] = []
    for name in SAS_INPUT_FEATURES:
        val = features[name]
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(float(val))
        ):
            raise ValueError(f"Feature '{name}' must be a finite numeric value.")
        inputs_payload.append({"name": name, "value": float(val)})

    return {"inputs": inputs_payload}


def classify_operational_risk(
    score: float, threshold: float = OPERATIONAL_THRESHOLD
) -> dict[str, Any]:
    """Apply the operational classification threshold (0.39) externally.

    Note: The class-weighted SAS model score (`p_rodent_risk1`) is a relative
    risk score and must not be described as a calibrated real-world probability.
    """
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(float(score))
    ):
        raise ValueError("Model risk score must be a finite numeric value.")

    numeric_score = float(score)
    if not (0.0 <= numeric_score <= 1.0):
        raise ValueError(f"Model risk score {numeric_score} must be within [0, 1].")

    is_high = numeric_score >= float(threshold)
    return {
        "risk_score": numeric_score,
        "operational_threshold": float(threshold),
        "operational_class": 1 if is_high else 0,
        "operational_label": "High Risk" if is_high else "Low Risk",
        "score_interpretation_note": (
            "Class-weighted Gradient Boosting risk score (p_rodent_risk1); "
            "not a calibrated real-world probability."
        ),
    }
