"""Dynamic MLflow Model Registry versioning & governance demonstration script.

Preserves all existing MLflow experiments, runs, artifacts, and database records.
Does NOT retrain models or delete/move existing artifact folders.

Usage:
    # 1. Read-only inspection + artifact download & SHA-256 verification:
    python scripts/demo_mlflow_versioning.py

    # 2. Controlled governance demo (register v2 re-registration, promote -> verify -> rollback to v1):
    python scripts/demo_mlflow_versioning.py --demo-promote-and-rollback
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from mlflow.tracking import MlflowClient  # noqa: E402

from config import (  # noqa: E402
    ASTORE_FILENAME,
    CHAMPION_RUN_ID,
    EXPECTED_ASTORE_SHA256,
    EXPECTED_ASTORE_SIZE,
    MLFLOW_CHAMPION_ALIAS,
    MLFLOW_REGISTERED_MODEL,
    MLFLOW_TRACKING_URI,
    SAS_MODEL_VERSION,
)


def _sha256_file(path: Path) -> tuple[int, str]:
    raw = path.read_bytes()
    return len(raw), hashlib.sha256(raw).hexdigest()


def verify_existing_v1_download(client: MlflowClient) -> tuple[str, str]:
    """Verify existing v1 artifact URI and download + checksum the ASTORE artifact."""
    mv1 = client.get_model_version(MLFLOW_REGISTERED_MODEL, "1")
    print(f"[INFO] Version 1 source URI: {mv1.source}")
    print(f"[INFO] Version 1 run_id    : {mv1.run_id}")
    if "Leave it at the default setting" in (mv1.source or ""):
        print(
            "[NOTE] Detected MLflow default-artifact-root folder name "
            "'Leave it at the default setting.' in existing v1 source URI. "
            "Preserving it untouched to avoid breaking v1 provenance."
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        local_dir = Path(
            client.download_artifacts(mv1.run_id, "sas_model", dst_path=tmpdir)
        )
        downloaded_astore = local_dir / ASTORE_FILENAME
        if not downloaded_astore.is_file():
            raise FileNotFoundError(
                f"Downloaded artifact directory {local_dir} does not contain {ASTORE_FILENAME}"
            )
        size, sha = _sha256_file(downloaded_astore)
        print(f"[CHECK] Downloaded v1 ASTORE size  : {size:,} bytes (expected {EXPECTED_ASTORE_SIZE:,})")
        print(f"[CHECK] Downloaded v1 ASTORE SHA256: {sha}")
        if size != EXPECTED_ASTORE_SIZE or sha.lower() != EXPECTED_ASTORE_SHA256.lower():
            raise ValueError("Downloaded v1 ASTORE failed size/SHA-256 verification!")
        print("[PASS] Registered v1 ASTORE downloaded and verified successfully.\n")

    return mv1.source, mv1.run_id


def run_governance_demo(client: MlflowClient) -> None:
    """Demonstrate controlled v2 artifact re-registration, promotion, and rollback to v1."""
    source_uri, run_id = verify_existing_v1_download(client)

    existing_versions = {
        str(v.version): v
        for v in client.search_model_versions(f"name='{MLFLOW_REGISTERED_MODEL}'")
    }
    print(f"[INFO] Existing registered versions before demo: {sorted(existing_versions.keys())}")

    if "2" not in existing_versions:
        mv2 = client.create_model_version(
            name=MLFLOW_REGISTERED_MODEL,
            source=source_uri,
            run_id=run_id or CHAMPION_RUN_ID,
            description=(
                "Governance demonstration re-registration of the verified SAS Viya v1.1 "
                "Gradient Boosting ASTORE artifact. NOT a newly trained or improved model; "
                "preserves identical SHA-256 checksum and validation provenance."
            ),
        )
        v2_num = str(mv2.version)
        tags = {
            "framework": "SAS Viya",
            "artifact_format": "ASTORE",
            "sas_version": SAS_MODEL_VERSION,
            "sha256": EXPECTED_ASTORE_SHA256,
            "artifact_validation": "PASSED",
            "runtime_required": "SAS",
            "deployment_threshold": "0.39",
            "governance_demo": "true",
            "registration_type": "artifact_reregistration_not_retrained",
        }
        for key, value in tags.items():
            client.set_model_version_tag(MLFLOW_REGISTERED_MODEL, v2_num, key, value)
        print(f"[CREATED] Registered governance demo Version {v2_num} (verified ASTORE re-registration).")
    else:
        v2_num = "2"
        print("[INFO] Version 2 already exists; reusing it for alias promotion/rollback demo.")

    # Controlled promotion: @champion -> v2
    client.set_registered_model_alias(
        MLFLOW_REGISTERED_MODEL, MLFLOW_CHAMPION_ALIAS, v2_num
    )
    promoted = client.get_model_version_by_alias(
        MLFLOW_REGISTERED_MODEL, MLFLOW_CHAMPION_ALIAS
    )
    print(f"[PROMOTE] Dynamic @{MLFLOW_CHAMPION_ALIAS} now resolves to: v{promoted.version}")
    print(
        "[GOVERNANCE] Note: SAS MAS deployed endpoint (`rodentsense_ai_gb_v1`, MAS v2.0) "
        "remains independent and unchanged by MLflow alias updates."
    )

    # Controlled rollback: @champion -> v1
    client.set_registered_model_alias(
        MLFLOW_REGISTERED_MODEL, MLFLOW_CHAMPION_ALIAS, "1"
    )
    restored = client.get_model_version_by_alias(
        MLFLOW_REGISTERED_MODEL, MLFLOW_CHAMPION_ALIAS
    )
    print(f"[ROLLBACK] Dynamic @{MLFLOW_CHAMPION_ALIAS} restored cleanly to: v{restored.version}")
    assert str(restored.version) == "1"
    print("\n[PASS] MLflow dynamic versioning, promotion, and rollback demonstration completed.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify MLflow artifact download and optionally demonstrate controlled v2 promotion & rollback."
    )
    parser.add_argument(
        "--demo-promote-and-rollback",
        action="store_true",
        help="Register verified ASTORE as governance demo v2, promote @champion to v2, then roll back to v1.",
    )
    args = parser.parse_args()

    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    if args.demo_promote_and_rollback:
        run_governance_demo(client)
    else:
        verify_existing_v1_download(client)
        champ = client.get_model_version_by_alias(
            MLFLOW_REGISTERED_MODEL, MLFLOW_CHAMPION_ALIAS
        )
        print(f"[INFO] Active @{MLFLOW_CHAMPION_ALIAS} version: v{champ.version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
