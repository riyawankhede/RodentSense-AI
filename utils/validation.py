"""Input and SAS MAS response validation utilities for RodentSense AI."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from config import (
    EVALUATION_PERIOD_LABEL,
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
    NYC_BOROUGHS,
    NYC_LAT_LOWER_BOUND,
    NYC_LAT_UPPER_BOUND,
    NYC_LON_LOWER_BOUND,
    NYC_LON_UPPER_BOUND,
    TRAINING_PERIOD_LABEL,
    YEAR_MAX,
    YEAR_MIN,
)

_ZIP_RE = re.compile(r"^\d{5}$")
_BOROUGH_CANONICAL = {b.lower(): b for b in NYC_BOROUGHS}


@dataclass(frozen=True)
class ValidationIssue:
    """Represents a single validation error or non-blocking warning."""

    field: str
    message: str
    severity: str = "error"  # "error" or "warning"
    code: str = "validation_issue"


@dataclass
class ValidationResult:
    """Aggregated validation result with errors and warnings separated."""

    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0

    def add_error(
        self, field_name: str, message: str, code: str = "invalid_input"
    ) -> None:
        self.errors.append(
            ValidationIssue(
                field=field_name, message=message, severity="error", code=code
            )
        )

    def add_warning(
        self, field_name: str, message: str, code: str = "input_warning"
    ) -> None:
        self.warnings.append(
            ValidationIssue(
                field=field_name, message=message, severity="warning", code=code
            )
        )

    def has_error_code(self, code: str) -> bool:
        return any(issue.code == code for issue in self.errors)


@dataclass
class RawInspectionInput:
    """User-friendly raw input payload prior to SAS feature preprocessing."""

    borough: str | None
    zip_code: str | None
    latitude: float | None
    longitude: float | None
    inspection_date: date | str | None
    property_prev_count: int | None
    property_prev_rat_cases: int | None
    previous_result: int | None
    days_since_last_inspection: float | None
    zip_freq_enc: float | None = None


def _is_real_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_inspection_date(value: date | datetime | str | None) -> date | None:
    """Parse an inspection date into a Python date object."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return date.fromisoformat(text)
        except ValueError:
            return None
    return None


def normalize_borough(borough: str | None) -> str | None:
    """Return canonical NYC borough name or None if invalid."""
    if not isinstance(borough, str):
        return None
    return _BOROUGH_CANONICAL.get(borough.strip().lower())


def validate_historical_risk(value: Any) -> ValidationResult:
    """Validate that a historical property risk value is finite and in [0, 1]."""
    result = ValidationResult()
    if value is None:
        result.add_error(
            "property_hist_risk",
            "Historical property risk is required.",
            code="missing_value",
        )
        return result
    if not _is_real_number(value):
        result.add_error(
            "property_hist_risk",
            "Historical property risk must be a finite numeric value.",
            code="invalid_historical_risk",
        )
        return result

    numeric = float(value)
    if numeric < 0.0 or numeric > 1.0:
        result.add_error(
            "property_hist_risk",
            "Historical property risk must be between 0.0 and 1.0 inclusive.",
            code="invalid_historical_risk",
        )
    return result


def validate_raw_input(
    raw: RawInspectionInput,
    zip_mapping: dict[str, float] | None = None,
) -> ValidationResult:
    """Validate all user-supplied inspection inputs before preprocessing."""
    result = ValidationResult()

    # 1. Borough
    if raw.borough is None or (
        isinstance(raw.borough, str) and not raw.borough.strip()
    ):
        result.add_error(
            "borough", "Borough is required.", code="missing_value"
        )
    elif normalize_borough(raw.borough) is None:
        result.add_error(
            "borough",
            f"Unsupported borough '{raw.borough}'. Expected one of: {', '.join(NYC_BOROUGHS)}.",
            code="invalid_borough",
        )

    # 2. Inspection date & extrapolation warning
    parsed_date = parse_inspection_date(raw.inspection_date)
    if parsed_date is None:
        result.add_error(
            "inspection_date",
            "A valid proposed inspection date (YYYY-MM-DD) is required.",
            code="missing_value",
        )
    else:
        if parsed_date.year > 2019:
            result.add_warning(
                "inspection_date",
                (
                    f"Inspection year {parsed_date.year} exceeds the historical "
                    f"training ({TRAINING_PERIOD_LABEL}) and evaluation "
                    f"({EVALUATION_PERIOD_LABEL}) periods. Predictions represent "
                    "temporal extrapolation (year_norm is not clipped to 1.0)."
                ),
                code="temporal_extrapolation",
            )
        elif parsed_date.year < YEAR_MIN:
            result.add_warning(
                "inspection_date",
                (
                    f"Inspection year {parsed_date.year} precedes the training "
                    f"period ({YEAR_MIN}–{YEAR_MAX})."
                ),
                code="temporal_extrapolation",
            )

    # 3. Latitude & Longitude (optional -> imputed with training medians; if supplied, must be valid NYC coords)
    if raw.latitude is None:
        result.add_warning(
            "latitude",
            "Latitude missing; the SAS training median (40.7880407) will be imputed.",
            code="imputed_latitude",
        )
    elif not _is_real_number(raw.latitude):
        result.add_error(
            "latitude",
            "Latitude must be a finite numeric value.",
            code="invalid_latitude",
        )
    else:
        lat = float(raw.latitude)
        if not (NYC_LAT_LOWER_BOUND <= lat <= NYC_LAT_UPPER_BOUND):
            result.add_error(
                "latitude",
                (
                    f"Latitude {lat:.6f} is outside valid New York City bounds "
                    f"[{NYC_LAT_LOWER_BOUND}, {NYC_LAT_UPPER_BOUND}]."
                ),
                code="invalid_latitude",
            )
        elif not (LAT_MIN <= lat <= LAT_MAX):
            result.add_warning(
                "latitude",
                (
                    f"Latitude {lat:.6f} is slightly outside the training range "
                    f"[{LAT_MIN}, {LAT_MAX}]."
                ),
                code="latitude_range_warning",
            )

    if raw.longitude is None:
        result.add_warning(
            "longitude",
            "Longitude missing; the SAS training median (-73.9320573) will be imputed.",
            code="imputed_longitude",
        )
    elif not _is_real_number(raw.longitude):
        result.add_error(
            "longitude",
            "Longitude must be a finite numeric value.",
            code="invalid_longitude",
        )
    else:
        lon = float(raw.longitude)
        if not (NYC_LON_LOWER_BOUND <= lon <= NYC_LON_UPPER_BOUND):
            result.add_error(
                "longitude",
                (
                    f"Longitude {lon:.6f} is outside valid New York City bounds "
                    f"[{NYC_LON_LOWER_BOUND}, {NYC_LON_UPPER_BOUND}]."
                ),
                code="invalid_longitude",
            )
        elif not (LON_MIN <= lon <= LON_MAX):
            result.add_warning(
                "longitude",
                (
                    f"Longitude {lon:.6f} is slightly outside the training range "
                    f"[{LON_MIN}, {LON_MAX}]."
                ),
                code="longitude_range_warning",
            )

    # 4. Historical inspection counts & consistency
    prev_count_valid = False
    rat_cases_valid = False
    prev_result_valid = False
    days_valid = False

    if raw.property_prev_count is None:
        result.add_error(
            "property_prev_count",
            "Previous inspection count is required.",
            code="missing_value",
        )
    elif not _is_exact_int(raw.property_prev_count) or raw.property_prev_count < 0:
        result.add_error(
            "property_prev_count",
            "Previous inspection count must be a non-negative integer.",
            code="negative_count",
        )
    else:
        prev_count_valid = True

    if raw.property_prev_rat_cases is None:
        result.add_error(
            "property_prev_rat_cases",
            "Previous infestation count is required.",
            code="missing_value",
        )
    elif (
        not _is_exact_int(raw.property_prev_rat_cases)
        or raw.property_prev_rat_cases < 0
    ):
        result.add_error(
            "property_prev_rat_cases",
            "Previous infestation count must be a non-negative integer.",
            code="negative_count",
        )
    else:
        rat_cases_valid = True

    if raw.previous_result is None:
        result.add_error(
            "previous_result",
            "Previous inspection result is required (-1, 0, or 1).",
            code="missing_value",
        )
    elif (
        not _is_exact_int(raw.previous_result)
        or raw.previous_result not in (-1, 0, 1)
    ):
        result.add_error(
            "previous_result",
            "Previous inspection result must be -1 (No previous), 0 (Passed), or 1 (Active Rat Signs).",
            code="invalid_previous_result",
        )
    else:
        prev_result_valid = True

    if raw.days_since_last_inspection is None:
        result.add_error(
            "days_since_last_inspection",
            "Days since last inspection is required.",
            code="missing_value",
        )
    elif (
        not _is_real_number(raw.days_since_last_inspection)
        or float(raw.days_since_last_inspection) < 0.0
    ):
        result.add_error(
            "days_since_last_inspection",
            "Days since last inspection must be a non-negative number.",
            code="negative_days",
        )
    else:
        days_valid = True

    if prev_count_valid and rat_cases_valid:
        assert raw.property_prev_count is not None
        assert raw.property_prev_rat_cases is not None
        if raw.property_prev_rat_cases > raw.property_prev_count:
            result.add_error(
                "property_prev_rat_cases",
                "Previous infestation count cannot exceed previous inspection count.",
                code="inconsistent_history",
            )

    if prev_count_valid:
        assert raw.property_prev_count is not None
        if raw.property_prev_count == 0:
            if prev_result_valid and raw.previous_result != -1:
                result.add_error(
                    "previous_result",
                    "When previous inspection count is 0, previous result must be -1 (No previous inspection).",
                    code="inconsistent_history",
                )
            if days_valid and float(raw.days_since_last_inspection or 0.0) != 0.0:
                result.add_error(
                    "days_since_last_inspection",
                    "When previous inspection count is 0, days since last inspection must be 0.",
                    code="inconsistent_history",
                )
        else:
            if prev_result_valid and raw.previous_result == -1:
                result.add_error(
                    "previous_result",
                    "When previous inspections exist, previous result must be 0 (Passed) or 1 (Active Rat Signs).",
                    code="inconsistent_history",
                )
            if (
                prev_result_valid
                and rat_cases_valid
                and raw.previous_result == 1
                and raw.property_prev_rat_cases == 0
            ):
                result.add_error(
                    "property_prev_rat_cases",
                    "Previous result is Active Rat Signs (1), so previous infestation count must be at least 1.",
                    code="inconsistent_history",
                )
            if (
                prev_result_valid
                and rat_cases_valid
                and raw.previous_result == 0
                and raw.property_prev_rat_cases == raw.property_prev_count
            ):
                result.add_error(
                    "previous_result",
                    "Previous result is Passed Inspection (0), which conflicts with 100% previous infestation history.",
                    code="inconsistent_history",
                )

    # 5. ZIP code & official SAS ZIP frequency encoding
    if raw.zip_freq_enc is not None:
        if not _is_real_number(raw.zip_freq_enc) or float(raw.zip_freq_enc) < 0.0:
            result.add_error(
                "zip_freq_enc",
                "ZIP frequency encoding must be a non-negative finite number.",
                code="invalid_zip_freq",
            )
    else:
        if raw.zip_code is None or not str(raw.zip_code).strip():
            result.add_error(
                "zip_code",
                "A 5-digit NYC ZIP code is required (or a verified SAS zip_freq_enc value).",
                code="missing_value",
            )
        else:
            clean_zip = str(raw.zip_code).strip()
            if clean_zip != "0" and not _ZIP_RE.match(clean_zip):
                result.add_error(
                    "zip_code",
                    f"ZIP code '{clean_zip}' must be a valid 5-digit code (or '0' for SAS missing-ZIP category).",
                    code="invalid_zip_code",
                )
            elif zip_mapping is None:
                result.add_error(
                    "zip_code",
                    (
                        "Original SAS training ZIP frequency mapping artifact "
                        "(data/zip_freq_mapping.json or .csv) is unavailable. "
                        "Export the training ZIP frequency table from SAS Viya; "
                        "ZIP frequencies are never invented."
                    ),
                    code="zip_mapping_unavailable",
                )
            elif clean_zip not in zip_mapping:
                result.add_error(
                    "zip_code",
                    f"ZIP code '{clean_zip}' was not found in the exported SAS training ZIP frequency mapping.",
                    code="unknown_zip_code",
                )

    return result


def validate_mas_outputs(
    outputs: Any, sum_tolerance: float = 1e-3
) -> ValidationResult:
    """Validate outputs returned by the SAS MAS `score` step."""
    result = ValidationResult()

    if not isinstance(outputs, dict):
        result.add_error(
            "response",
            "SAS MAS response outputs must be a dictionary.",
            code="invalid_response",
        )
        return result

    p1_raw = outputs.get("p_rodent_risk1")
    p0_raw = outputs.get("p_rodent_risk0")

    if p1_raw is None:
        result.add_error(
            "p_rodent_risk1",
            "Missing required prediction score 'p_rodent_risk1' in SAS MAS response.",
            code="missing_score",
        )
    elif not _is_real_number(p1_raw):
        result.add_error(
            "p_rodent_risk1",
            "Prediction score 'p_rodent_risk1' is not a finite number.",
            code="invalid_score",
        )
    else:
        p1 = float(p1_raw)
        if not (0.0 <= p1 <= 1.0):
            result.add_error(
                "p_rodent_risk1",
                f"Prediction score p_rodent_risk1={p1} is outside the valid [0, 1] range.",
                code="score_out_of_range",
            )

    if p0_raw is None:
        result.add_error(
            "p_rodent_risk0",
            "Missing complementary score 'p_rodent_risk0' in SAS MAS response.",
            code="missing_score",
        )
    elif not _is_real_number(p0_raw):
        result.add_error(
            "p_rodent_risk0",
            "Complementary score 'p_rodent_risk0' is not a finite number.",
            code="invalid_score",
        )
    else:
        p0 = float(p0_raw)
        if not (0.0 <= p0 <= 1.0):
            result.add_error(
                "p_rodent_risk0",
                f"Complementary score p_rodent_risk0={p0} is outside the valid [0, 1] range.",
                code="score_out_of_range",
            )

    if result.is_valid:
        prob_sum = float(p0_raw) + float(p1_raw)
        if abs(prob_sum - 1.0) > sum_tolerance:
            result.add_error(
                "probability_sum",
                (
                    f"Score sum validation failed: p_rodent_risk0 + p_rodent_risk1 = "
                    f"{prob_sum:.6f} (expected 1.0 within tolerance {sum_tolerance})."
                ),
                code="invalid_probability_sum",
            )

    warn_val = outputs.get("_warn_")
    if warn_val is not None and str(warn_val).strip():
        result.add_warning(
            "_warn_",
            f"SAS MAS scoring returned model warning flag: '{str(warn_val).strip()}'.",
            code="sas_model_warning",
        )

    return result
