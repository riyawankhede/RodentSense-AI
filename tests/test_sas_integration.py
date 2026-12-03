"""Optional real authenticated SAS Viya MAS integration tests.

Kept strictly separate from offline unit tests. Automatically skipped unless
`RUN_SAS_INTEGRATION_TESTS=1` and `SAS_ACCESS_TOKEN` are configured.
Never mocks SAS responses or reports mocked output as live SAS execution.
"""

from __future__ import annotations

import math
import os
from datetime import date

import pytest

from config import OPERATIONAL_THRESHOLD, SAS_INPUT_FEATURES
from services.sas_api import SASModelClient
from utils.preprocessing import (
    load_zip_frequency_mapping,
    preprocess_inspection_input,
)
from utils.validation import RawInspectionInput

pytestmark = pytest.mark.integration

_SHOULD_RUN = (
    os.getenv("RUN_SAS_INTEGRATION_TESTS") == "1"
    and bool(os.getenv("SAS_ACCESS_TOKEN"))
)


@pytest.mark.skipif(
    not _SHOULD_RUN,
    reason="Set RUN_SAS_INTEGRATION_TESTS=1 and SAS_ACCESS_TOKEN to run live SAS MAS tests.",
)
def test_live_sas_mas_auth_schema_and_controlled_scoring() -> None:
    """Verify real SAS MAS authentication, 12-feature schema, and both controlled scenarios."""
    client = SASModelClient()

    # 1. Verify authentication and module availability
    module_status = client.get_module_metadata()
    assert module_status.connected, module_status.message
    assert module_status.authenticated, module_status.message

    # 2. Verify live `score` step input schema order
    schema = client.get_score_step_schema()
    assert schema["matches_expected_inputs"]
    assert schema["inputs"] == SAS_INPUT_FEATURES

    # 3. Verify official SAS training ZIP frequency mapping is present
    zip_mapping = load_zip_frequency_mapping()
    assert zip_mapping is not None and "11201" in zip_mapping, (
        "Official SAS training ZIP frequency mapping (data/zip_freq_mapping.csv) is required."
    )

    # 4. Build both verified controlled scenarios using reusable preprocessing
    #    (Midpoint normalized coords matching verified Brooklyn ZIP 11201 scenarios)
    low_raw = RawInspectionInput(
        borough="Brooklyn",
        zip_code="11201",
        latitude=40.70618235,
        longitude=-73.9784065,
        inspection_date=date(2016, 3, 15),
        property_prev_count=5,
        property_prev_rat_cases=0,
        previous_result=0,
        days_since_last_inspection=30.0,
    )
    high_raw = RawInspectionInput(
        borough="Brooklyn",
        zip_code="11201",
        latitude=40.70618235,
        longitude=-73.9784065,
        inspection_date=date(2016, 3, 15),
        property_prev_count=5,
        property_prev_rat_cases=4,
        previous_result=1,
        days_since_last_inspection=30.0,
    )

    low_features, low_val = preprocess_inspection_input(low_raw, zip_mapping=zip_mapping)
    high_features, high_val = preprocess_inspection_input(high_raw, zip_mapping=zip_mapping)
    assert low_val.is_valid
    assert high_val.is_valid
    assert high_features["property_hist_risk"] == pytest.approx(0.8)

    # 5. Execute actual live SAS MAS scoring requests
    low_res = client.predict(low_features, threshold=OPERATIONAL_THRESHOLD)
    high_res = client.predict(high_features, threshold=OPERATIONAL_THRESHOLD)

    for res in (low_res, high_res):
        assert math.isfinite(res.risk_score)
        assert math.isfinite(res.complementary_score)
        assert 0.0 <= res.risk_score <= 1.0
        assert 0.0 <= res.complementary_score <= 1.0
        assert abs((res.risk_score + res.complementary_score) - 1.0) < 1e-6
        assert res.sas_warning is None
        assert res.operational_threshold == pytest.approx(0.39)

    # 6. Validate scenario classifications and monotonic risk ordering
    assert low_res.operational_class == 0
    assert low_res.operational_label == "Low Risk"
    assert high_res.operational_class == 1
    assert high_res.operational_label == "High Risk"
    assert high_res.risk_score > low_res.risk_score
