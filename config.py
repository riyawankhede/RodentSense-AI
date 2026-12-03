"""Central configuration for RodentSense AI MLOps and Streamlit application.

Sensitive values (e.g., SAS_ACCESS_TOKEN, GITHUB_TOKEN) are read exclusively from
environment variables or Streamlit secrets and are never hardcoded or printed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"
STYLES_PATH = ASSETS_DIR / "styles" / "theme.css"
SAS_MODEL_DIR = BASE_DIR / "sas_model"

ASTORE_FILENAME = "RodentSense_GB_V1.astore"
ASTORE_PATH = SAS_MODEL_DIR / ASTORE_FILENAME
EXPECTED_ASTORE_SIZE = 18821
EXPECTED_ASTORE_SHA256 = (
    "5b8122423094b3a2c22e55450df77666de0b00ffb3d80f0ccf37cfbc30d8bda3"
)

ZIP_FREQ_MAPPING_JSON = DATA_DIR / "zip_freq_mapping.json"
ZIP_FREQ_MAPPING_CSV = DATA_DIR / "zip_freq_mapping.csv"
MONITORING_SNAPSHOT_PATH = DATA_DIR / "sas_monitoring_snapshot.json"
PYTEST_REPORT_PATH = DATA_DIR / "latest_pytest_report.json"
LIVE_PREDICTION_LOG_PATH = DATA_DIR / "live_prediction_log.jsonl"


# ---------------------------------------------------------------------------
# Application & Modeling Metadata (Source of Truth: SAS Viya)
# ---------------------------------------------------------------------------
APP_TITLE = "RodentSense AI"
APP_SUBTITLE = (
    "Intelligent Rodent Infestation Prediction and Urban Risk Monitoring System"
)
DATASET_NAME = "ACADEMIC.NYC_RODENT_INSPECTIONS"
ORIGINAL_VARIABLES = 20
TARGET_VARIABLE = "RODENT_RISK"
TASK_TYPE = "Binary Classification"

ORIGINAL_RECORDS = 1_727_118
ML_RECORDS = 1_092_785
TRAINING_RECORDS = 680_452
VALIDATION_RECORDS = 156_002
TESTING_RECORDS = 256_331

MODELING_PERIOD_LABEL = "2009–2019"
TRAINING_PERIOD_LABEL = "2009–2016"
VALIDATION_PERIOD_LABEL = "2017"
TESTING_PERIOD_LABEL = "2018–2019"
EVALUATION_PERIOD_LABEL = "2017–2019"

CHAMPION_ALGORITHM = "Gradient Boosting"
SAS_MODEL_VERSION = "1.1"
SAS_MAS_VERSION_DISPLAY = "2.0"
SAS_DEFAULT_THRESHOLD = 0.50
OPERATIONAL_THRESHOLD = 0.39
LIVE_DRIFT_MIN_OBSERVATIONS = 30

CLASS_LABELS = {
    0: "Passed Inspection",
    1: "Active Rat Signs",
}

NYC_BOROUGHS = [
    "Manhattan",
    "Brooklyn",
    "Bronx",
    "Queens",
    "Staten Island",
]


# ---------------------------------------------------------------------------
# Original SAS Training Preprocessing Constants (DO NOT MODIFY)
# ---------------------------------------------------------------------------
LAT_MIN = 40.4997985
LAT_MAX = 40.9125662
LON_MIN = -74.2548950
LON_MAX = -73.7019180
YEAR_MIN = 2009
YEAR_MAX = 2016
LAT_MEDIAN = 40.7880407
LON_MEDIAN = -73.9320573

# Valid NYC geographic bounding box (slightly wider than training min/max
# to allow valid NYC boundary coordinates while rejecting non-NYC points).
NYC_LAT_LOWER_BOUND = 40.4770
NYC_LAT_UPPER_BOUND = 40.9180
NYC_LON_LOWER_BOUND = -74.2600
NYC_LON_UPPER_BOUND = -73.6990


# ---------------------------------------------------------------------------
# Verified SAS Micro Analytic Service (MAS) Configuration
# ---------------------------------------------------------------------------
SAS_BASE_URL = os.getenv(
    "SAS_BASE_URL", "https://vfl-050.engage.sas.com"
).rstrip("/")
SAS_MAS_MODULE_ID = os.getenv("SAS_MAS_MODULE_ID", "rodentsense_ai_gb_v1")
SAS_MAS_MODULE_NAME = os.getenv("SAS_MAS_MODULE_NAME", "RodentSense_AI_GB_V1")
SAS_MAS_MODULE_PATH = f"/microanalyticScore/modules/{SAS_MAS_MODULE_ID}"
SAS_MAS_STEPS_PATH = f"{SAS_MAS_MODULE_PATH}/steps"
SAS_MAS_SCORE_PATH = f"{SAS_MAS_STEPS_PATH}/score"
SAS_API_TIMEOUT_SECONDS = int(os.getenv("SAS_API_TIMEOUT_SECONDS", "30"))
SAS_VERIFY_TLS = True  # TLS verification is always enforced.

# Exact 12 ordered decimal inputs verified from SAS MAS /steps metadata
SAS_INPUT_FEATURES: list[str] = [
    "borough_brooklyn",
    "borough_manhattan",
    "days_since_last_inspection",
    "latitude_norm",
    "longitude_norm",
    "month_cos",
    "previous_result",
    "property_hist_risk",
    "property_prev_count",
    "property_prev_rat_cases",
    "year_norm",
    "zip_freq_enc",
]

# Exact 7 outputs verified from SAS MAS /steps metadata
SAS_OUTPUT_FIELDS: list[str] = [
    "em_classification",
    "em_eventprobability",
    "em_probability",
    "i_rodent_risk",
    "p_rodent_risk0",
    "p_rodent_risk1",
    "_warn_",
]


# ---------------------------------------------------------------------------
# Existing MLflow Tracking & Model Registry Configuration
# ---------------------------------------------------------------------------
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"
).rstrip("/")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "RodentSense_AI")
MLFLOW_REGISTERED_MODEL = os.getenv(
    "MLFLOW_REGISTERED_MODEL", "RodentSense_GradientBoosting"
)
MLFLOW_CHAMPION_ALIAS = os.getenv("MLFLOW_CHAMPION_ALIAS", "champion")
CHAMPION_RUN_ID = os.getenv(
    "MLFLOW_CHAMPION_RUN_ID", "952e4ffc72174fff820b5d2e62052f8d"
)


# ---------------------------------------------------------------------------
# GitHub & CI/CD Configuration
# ---------------------------------------------------------------------------
GITHUB_REPO = os.getenv("GITHUB_REPO", "riyawankhede/RodentSense-AI")
GITHUB_WORKFLOW_FILENAME = "python-ci.yml"


# ---------------------------------------------------------------------------
# Deployment Environment Detection (Local Full MLOps vs Hosted Render Cloud)
# ---------------------------------------------------------------------------
def is_hosted_cloud_mode() -> bool:
    """Return True when running on Render or another hosted cloud environment."""
    return (
        os.getenv("RENDER", "").lower() == "true"
        or os.getenv("DEPLOYMENT_ENV", "").strip().lower() in ("render", "cloud", "hosted")
        or bool(os.getenv("RENDER_SERVICE_ID"))
    )


def get_runtime_deployment_info() -> dict[str, Any]:
    """Return actual runtime deployment identity from Render or local environment."""
    hosted = is_hosted_cloud_mode()
    commit_sha = (
        os.getenv("RENDER_GIT_COMMIT")
        or os.getenv("APP_GIT_COMMIT")
        or None
    )
    external_url = (
        os.getenv("RENDER_EXTERNAL_URL")
        or os.getenv("RENDER_SERVICE_URL")
        or None
    )
    return {
        "is_hosted_cloud": hosted,
        "environment_label": (
            "Hosted Cloud (Render Native Python)"
            if hosted
            else "Local Full MLOps Workstation"
        ),
        "service_name": os.getenv("RENDER_SERVICE_NAME", "rodentsense-ai") if hosted else "local-streamlit",
        "external_url": external_url,
        "deployed_commit_sha": commit_sha,
        "deployed_commit_short": commit_sha[:8] if commit_sha else None,
        "port": os.getenv("PORT", "8501"),
        "instance_plan": "Render Free Tier (Native Python, No Docker)" if hosted else "Local Windows Python 3.12",
    }


# ---------------------------------------------------------------------------
# Verified SAS Viya Evaluation Benchmarks (Validation @ 0.50 vs Test @ 0.39)
# ---------------------------------------------------------------------------
VALIDATION_BENCHMARK_MODELS: list[dict[str, Any]] = [
    {
        "model": "Logistic Regression",
        "mlflow_run_name": "Logistic Regression",
        "validation_accuracy": 0.7832,
        "validation_auc": 0.7686,
        "validation_ks": 0.4228,
        "validation_ase": 0.1810,
        "validation_lift_10": 3.6819,
        "status": "Challenger",
    },
    {
        "model": "Decision Tree",
        "mlflow_run_name": "Decision Tree",
        "validation_accuracy": 0.7908,
        "validation_auc": 0.7526,
        "validation_ks": 0.4229,
        "validation_ase": 0.1894,
        "validation_lift_10": 3.7503,
        "status": "Challenger",
    },
    {
        "model": "Random Forest",
        "mlflow_run_name": "Forest",
        "validation_accuracy": 0.6874,
        "validation_auc": 0.7816,
        "validation_ks": 0.4237,
        "validation_ase": 0.2054,
        "validation_lift_10": 3.7055,
        "status": "Challenger",
    },
    {
        "model": "Gradient Boosting",
        "mlflow_run_name": "Gradient Boosting",
        "validation_accuracy": 0.8767,
        "validation_auc": 0.7817,
        "validation_ks": 0.4356,
        "validation_ase": 0.1210,
        "validation_lift_10": 3.7995,
        "status": "Champion",
    },
    {
        "model": "Neural Network",
        "mlflow_run_name": "Neural Network",
        "validation_accuracy": 0.8057,
        "validation_auc": 0.7688,
        "validation_ks": 0.4298,
        "validation_ase": 0.1908,
        "validation_lift_10": 3.6617,
        "status": "Challenger",
    },
]

OPERATIONAL_TEST_METRICS: dict[str, Any] = {
    "partition": "Testing",
    "records": TESTING_RECORDS,
    "threshold": OPERATIONAL_THRESHOLD,
    "accuracy": 0.8536,
    "precision": 0.4283,
    "recall": 0.4905,
    "specificity": 0.9058,
    "f1_score": 0.4573,
    "confusion_matrix": {
        "tn": 202_997,
        "fp": 21_102,
        "fn": 16_421,
        "tp": 15_811,
    },
}


def get_secret(key: str, default: str | None = None) -> str | None:
    """Retrieve a secret from environment variables or Streamlit secrets.

    Never logs or exposes secret values.
    """
    env_val = os.getenv(key)
    if env_val:
        return env_val.strip()

    try:
        import streamlit as st  # local import so non-UI code has no hard dep

        if key in st.secrets:
            secret_val = str(st.secrets[key]).strip()
            if secret_val:
                return secret_val
    except Exception:
        pass

    return default
