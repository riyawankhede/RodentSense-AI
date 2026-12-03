
import mlflow
import hashlib
from pathlib import Path
from mlflow.tracking import MlflowClient

# MLflow configuration
mlflow.set_tracking_uri("http://127.0.0.1:5001")

client = MlflowClient()

MODEL_NAME = "RodentSense_GradientBoosting"
RUN_ID = "952e4ffc72174fff820b5d2e62052f8d"

MODEL_PATH = Path("sas_model/RodentSense_GB_V1.astore")

# 1. Model artifact validation
if not MODEL_PATH.is_file():
    raise FileNotFoundError("SAS model artifact not found.")

file_size = MODEL_PATH.stat().st_size

if file_size != 18821:
    raise ValueError("Model file size verification failed.")

# 2. Generate SHA-256 checksum
sha256 = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

print("Model artifact validation: PASSED")
print("Model size:", file_size, "bytes")
print("SHA-256:", sha256)

# 3. Attach model artifact to existing experiment run
client.log_artifact(
    RUN_ID,
    str(MODEL_PATH),
    artifact_path="sas_model"
)

# 4. Store model metadata
metadata = {
    "algorithm": "Gradient Boosting",
    "training_platform": "SAS Viya",
    "sas_model_version": "1.1",
    "artifact_format": "SAS ASTORE",
    "artifact_size": file_size,
    "sha256": sha256,
    "target": "RODENT_RISK",
    "validation_auc": 0.7817,
    "validation_ks": 0.4356,
    "validation_accuracy": 0.8767,
    "operational_threshold": 0.39,
    "scoring_runtime": "SAS",
    "input_features": 12
}

client.log_dict(
    RUN_ID,
    metadata,
    "sas_model/model_metadata.json"
)

# 5. Create registered model if it does not exist
existing_models = client.search_registered_models(
    filter_string=f"name = '{MODEL_NAME}'"
)

if not existing_models:
    client.create_registered_model(MODEL_NAME)

# 6. Register the actual SAS artifact as a model version
run = client.get_run(RUN_ID)

source = (
    run.info.artifact_uri.rstrip("/")
    + "/sas_model"
)

version = client.create_model_version(
    name=MODEL_NAME,
    source=source,
    run_id=RUN_ID
)

# 7. Add model version metadata
tags = {
    "framework": "SAS Viya",
    "artifact_format": "ASTORE",
    "sas_version": "1.1",
    "sha256": sha256,
    "model_status": "Champion",
    "artifact_validation": "PASSED",
    "runtime_required": "SAS",
    "deployment_threshold": "0.39"
}

for key, value in tags.items():
    client.set_model_version_tag(
        MODEL_NAME,
        version.version,
        key,
        value
    )

# 8. Assign champion alias
client.set_registered_model_alias(
    MODEL_NAME,
    "champion",
    version.version
)

client.update_model_version(
    name=MODEL_NAME,
    version=version.version,
    description=(
        "Original SAS Viya Gradient Boosting champion "
        "for rodent infestation risk prediction. "
        "Requires a compatible SAS scoring runtime."
    )
)

print("\nMODEL REGISTRATION SUCCESSFUL")
print("Registered model:", MODEL_NAME)
print("MLflow version:", version.version)
print("Model alias: champion")
print("SAS model version: 1.1")
