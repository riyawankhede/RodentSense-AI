"""Package a clean, versioned, non-sensitive release artifact for GitHub Continuous Delivery.

Uses a strict allowlist AND a defense-in-depth exclusion audit so confidential
artifacts (`.env`, `.astore`, `mlflow.db`, `zip_freq_mapping.csv`, local
prediction logs, virtual environments, credentials) can NEVER enter a release.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent

ALLOWLIST_FILES = [
    "app.py",
    "config.py",
    "requirements.txt",
    "pytest.ini",
    "ruff.toml",
    ".env.example",
    ".gitignore",
    "README.md",
    "track_sas_models.py",
    "register_sas_model.py",
    "verify_live_prediction.py",
    "01_Data_Initialization.sas",
    "02_Data_Validation.sas",
    "03_Model_Scoring.sas",
    "04_Prediction_Validation.sas",
    "05_Monitoring_Preparation.sas",
    ".streamlit/config.toml",
    ".github/workflows/cicd.yml",
    ".github/workflows/python-ci.yml",
    "assets/styles/theme.css",
    "assets/images/.gitkeep",
    "data/sas_monitoring_snapshot.json",
    "data/zip_freq_mapping.example.csv",
]

ALLOWLIST_PYTHON_DIRS = [
    "scripts",
    "services",
    "utils",
    "views",
    "tests",
]

FORBIDDEN_NAME_MARKERS = (
    ".astore",
    ".db",
    ".sqlite",
    ".pem",
    ".key",
    ".jsonl",
    ".parquet",
    ".sas7bdat",
    "credentials",
    "secrets.toml",
    "zip_freq_mapping.csv",
    "zip_freq_mapping.json",
    "latest_pytest_report.json",
    "Leave it at the default setting",
)


def _is_forbidden_path(rel_posix: str) -> bool:
    name = Path(rel_posix).name
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return True
    lowered = rel_posix.lower()
    if any(part in (".venv", "venv", ".git", "__pycache__", "mlruns", "mlartifacts") for part in Path(rel_posix).parts):
        return True
    return any(marker.lower() in lowered for marker in FORBIDDEN_NAME_MARKERS)


def collect_release_files(source_dir: Path = BASE_DIR) -> list[Path]:
    """Collect strictly allowlisted, non-sensitive release files sorted by POSIX path."""
    selected: dict[str, Path] = {}

    for rel in ALLOWLIST_FILES:
        candidate = source_dir / rel
        if candidate.is_file():
            selected[rel] = candidate

    for folder in ALLOWLIST_PYTHON_DIRS:
        folder_path = source_dir / folder
        if not folder_path.is_dir():
            continue
        for py_file in sorted(folder_path.glob("*.py")):
            if py_file.is_file():
                rel_posix = py_file.relative_to(source_dir).as_posix()
                selected[rel_posix] = py_file

    # Defense-in-depth forbidden-artifact check
    for rel_posix in selected:
        if _is_forbidden_path(rel_posix):
            raise ValueError(
                f"Security gate blocked forbidden file from release bundle: {rel_posix}"
            )

    return [selected[k] for k in sorted(selected)]


def build_release_bundle(
    *,
    version: str,
    commit_sha: str,
    source_dir: Path = BASE_DIR,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Create versioned tar.gz archive, SHA256SUMS.txt, and release_manifest.json."""
    clean_version = version.strip().replace("/", "-").replace(" ", "-")
    if not clean_version:
        raise ValueError("Release version must be non-empty.")

    dest_dir = output_dir or (source_dir / "dist")
    dest_dir.mkdir(parents=True, exist_ok=True)

    files = collect_release_files(source_dir=source_dir)
    if not files:
        raise ValueError(f"No release files found in {source_dir}.")

    archive_name = f"rodentsense-ai-{clean_version}.tar.gz"
    archive_path = dest_dir / archive_name

    included_rel_paths: list[str] = []
    with tarfile.open(archive_path, "w:gz") as tar:
        for file_path in files:
            rel_posix = file_path.relative_to(source_dir).as_posix()
            if _is_forbidden_path(rel_posix):
                raise ValueError(f"Blocked forbidden file: {rel_posix}")
            tar.add(file_path, arcname=f"rodentsense-ai-{clean_version}/{rel_posix}")
            included_rel_paths.append(rel_posix)

    archive_bytes = archive_path.read_bytes()
    archive_sha256 = hashlib.sha256(archive_bytes).hexdigest()
    archive_size = len(archive_bytes)

    checksum_path = dest_dir / "SHA256SUMS.txt"
    checksum_path.write_text(f"{archive_sha256}  {archive_name}\n", encoding="utf-8")

    manifest: dict[str, Any] = {
        "application": "RodentSense AI",
        "version": clean_version,
        "commit_sha": commit_sha,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "archive_filename": archive_name,
        "archive_size_bytes": archive_size,
        "archive_sha256": archive_sha256,
        "file_count": len(included_rel_paths),
        "included_files": included_rel_paths,
        "excluded_confidential_assets": [
            ".env / .streamlit/secrets.toml / SAS OAuth tokens",
            "sas_model/*.astore (confidential SAS model binary)",
            "data/zip_freq_mapping.csv (confidential SAS training mapping)",
            "mlflow.db / mlruns / Leave it at the default setting/",
            "data/live_prediction_log.jsonl",
        ],
    }

    manifest_path = dest_dir / "release_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "archive_path": archive_path,
        "checksum_path": checksum_path,
        "manifest_path": manifest_path,
        "manifest": manifest,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package a clean, versioned RodentSense AI release bundle."
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Release version label (e.g. v1.0.0 or sha-02a50ed2).",
    )
    parser.add_argument(
        "--commit",
        default=os.getenv("GITHUB_SHA", "local"),
        help="Git commit SHA associated with this release.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "dist",
        help="Directory to write release archive, SHA256SUMS.txt, and manifest.",
    )
    args = parser.parse_args(argv)

    version = args.version
    if not version:
        ref_name = os.getenv("GITHUB_REF_NAME", "")
        if ref_name.startswith("v"):
            version = ref_name
        else:
            short_sha = (args.commit or "local")[:8]
            version = f"ci-{short_sha}"

    result = build_release_bundle(
        version=version,
        commit_sha=args.commit,
        source_dir=BASE_DIR,
        output_dir=args.output_dir,
    )
    m = result["manifest"]
    print(f"[RELEASE] Packaged: {m['archive_filename']} ({m['archive_size_bytes']:,} bytes, {m['file_count']} files)")
    print(f"[RELEASE] SHA-256 : {m['archive_sha256']}")
    print(f"[RELEASE] Manifest: {result['manifest_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
