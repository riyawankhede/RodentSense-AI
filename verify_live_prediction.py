from services.sas_api import SASModelClient
from utils.preprocessing import load_zip_frequency_mapping

client = SASModelClient()
mapping = load_zip_frequency_mapping()

# Scenario 1: Lower historical infestation risk
low_risk_input = {
    "borough_brooklyn": 1.0,
    "borough_manhattan": 0.0,
    "days_since_last_inspection": 30.0,
    "latitude_norm": 0.5,
    "longitude_norm": 0.5,
    "month_cos": 0.5,
    "previous_result": 0.0,
    "property_hist_risk": 0.0,
    "property_prev_count": 5.0,
    "property_prev_rat_cases": 0.0,
    "year_norm": 1.0,
    "zip_freq_enc": mapping["11201"]
}

# Scenario 2: Higher historical infestation risk
high_risk_input = low_risk_input.copy()

high_risk_input.update({
    "previous_result": 1.0,
    "property_hist_risk": 0.8,
    "property_prev_rat_cases": 4.0
})

results = []

for name, features in [
    ("Lower historical risk", low_risk_input),
    ("Higher historical risk", high_risk_input)
]:
    result = client.predict(features)
    results.append(result)

    print("\n" + "=" * 50)
    print("Scenario:", name)
    print("Model:", result.model_name)
    print("Risk Score:", result.risk_score)
    print("Complementary Score:", result.complementary_score)
    print("Threshold:", result.operational_threshold)
    print("Risk Level:", result.operational_label)
    print("SAS Default Class:", result.sas_default_classification)
    print("SAS Warning:", result.sas_warning)
    print("Timestamp:", result.timestamp_utc)

    assert 0 <= result.risk_score <= 1
    assert abs(
        result.risk_score + result.complementary_score - 1
    ) < 0.000001

    assert not result.sas_warning

print("\n" + "=" * 50)
print("LIVE SAS PREDICTION TEST: PASSED")
print(
    "Dynamic score change:",
    results[0].risk_score != results[1].risk_score
)