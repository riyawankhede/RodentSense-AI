"""Unit tests for GitHub Actions release packaging and public GitHub Releases API."""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path
from unittest.mock import MagicMock

import requests

from scripts.package_release import build_release_bundle
from services.cicd_status import clear_github_status_cache, fetch_github_releases


def test_release_packager_creates_verified_bundle_and_excludes_secrets(tmp_path: Path) -> None:
    # Build a synthetic workspace containing BOTH safe allowlisted files AND forbidden confidential files
    src = tmp_path / "repo"
    (src / "services").mkdir(parents=True)
    (src / "sas_model").mkdir(parents=True)
    (src / "data").mkdir(parents=True)
    (src / "Leave it at the default setting").mkdir(parents=True)
    (src / ".venv").mkdir(parents=True)

    # Safe files
    (src / "app.py").write_text("print('ok')\n", encoding="utf-8")
    (src / "config.py").write_text("APP_TITLE = 'RodentSense AI'\n", encoding="utf-8")
    (src / "services" / "sas_api.py").write_text("# safe\n", encoding="utf-8")
    (src / "data" / "sas_monitoring_snapshot.json").write_text("{}\n", encoding="utf-8")
    (src / ".env.example").write_text("SAS_ACCESS_TOKEN=\n", encoding="utf-8")

    # Confidential / forbidden files that MUST NEVER enter a release archive
    (src / ".env").write_text("SAS_ACCESS_TOKEN=super-secret\n", encoding="utf-8")
    (src / "mlflow.db").write_bytes(b"sqlite-db")
    (src / "sas_model" / "RodentSense_GB_V1.astore").write_bytes(b"binary-astore")
    (src / "data" / "zip_freq_mapping.csv").write_text("ZIP_CODE,ZIP_FREQ_ENC\n11201,0.0086\n", encoding="utf-8")
    (src / "data" / "live_prediction_log.jsonl").write_text("{}\n", encoding="utf-8")
    (src / "Leave it at the default setting" / "secret.bin").write_bytes(b"private")
    (src / ".venv" / "pyvenv.cfg").write_text("home=x\n", encoding="utf-8")

    out = tmp_path / "dist"
    res = build_release_bundle(
        version="v1.0.0",
        commit_sha="02a50ed20c9f2a93f02a20e23ca581d56fede541",
        source_dir=src,
        output_dir=out,
    )

    archive = res["archive_path"]
    checksum_file = res["checksum_path"]
    manifest_file = res["manifest_path"]
    assert archive.is_file()
    assert checksum_file.is_file()
    assert manifest_file.is_file()

    # Verify SHA-256 matches archive bytes
    actual_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert actual_sha in checksum_file.read_text(encoding="utf-8")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["version"] == "v1.0.0"
    assert manifest["archive_sha256"] == actual_sha

    # Verify archive contents include safe files and ZERO confidential files
    with tarfile.open(archive, "r:gz") as tar:
        names = tar.getnames()

    assert any(n.endswith("/app.py") for n in names)
    assert any(n.endswith("/.env.example") for n in names)
    for forbidden in (
        "/.env",
        ".astore",
        "mlflow.db",
        "zip_freq_mapping.csv",
        "live_prediction_log.jsonl",
        "Leave it at the default setting",
        ".venv",
    ):
        assert not any(n.endswith(forbidden) or forbidden in n for n in names if not n.endswith(".env.example")), (
            f"Forbidden file leaked into release archive: {forbidden}"
        )


def test_fetch_github_releases_public_empty_and_rate_limit(monkeypatch) -> None:
    clear_github_status_cache()

    # 1. Published release with assets + caching
    rel_resp = MagicMock(spec=requests.Response)
    rel_resp.status_code = 200
    rel_resp.headers = {
        "X-RateLimit-Limit": "60",
        "X-RateLimit-Remaining": "54",
        "X-RateLimit-Reset": "1796330000",
    }
    rel_resp.text = ""
    rel_resp.json.return_value = [
        {
            "tag_name": "v1.0.0",
            "name": "RodentSense AI v1.0.0",
            "target_commitish": "main",
            "published_at": "2026-12-03T21:00:00Z",
            "draft": False,
            "prerelease": False,
            "html_url": "https://github.com/riyawankhede/RodentSense-AI/releases/tag/v1.0.0",
            "assets": [
                {
                    "name": "rodentsense-ai-v1.0.0.tar.gz",
                    "size": 45120,
                    "browser_download_url": "https://github.com/riyawankhede/RodentSense-AI/releases/download/v1.0.0/rodentsense-ai-v1.0.0.tar.gz",
                }
            ],
        }
    ]
    mock_get = MagicMock(return_value=rel_resp)
    monkeypatch.setattr(requests, "get", mock_get)

    r1 = fetch_github_releases(repo="riyawankhede/RodentSense-AI", token="")
    assert r1.delivery_state == "Published"
    assert r1.latest_release is not None
    assert r1.latest_release["tag_name"] == "v1.0.0"
    assert r1.latest_release["asset_count"] == 1
    assert r1.from_cache is False

    r2 = fetch_github_releases(repo="riyawankhede/RodentSense-AI", token="")
    assert r2.from_cache is True
    assert mock_get.call_count == 1

    # 2. No releases yet
    empty_resp = MagicMock(spec=requests.Response)
    empty_resp.status_code = 200
    empty_resp.headers = {"X-RateLimit-Limit": "60", "X-RateLimit-Remaining": "53"}
    empty_resp.text = ""
    empty_resp.json.return_value = []
    monkeypatch.setattr(requests, "get", MagicMock(return_value=empty_resp))
    empty = fetch_github_releases(
        repo="riyawankhede/RodentSense-AI", token="", use_cache=False
    )
    assert empty.delivery_state == "Not yet published"
    assert empty.latest_release is None

    # 3. Rate limit 403
    rl_resp = MagicMock(spec=requests.Response)
    rl_resp.status_code = 403
    rl_resp.headers = {
        "X-RateLimit-Limit": "60",
        "X-RateLimit-Remaining": "0",
        "X-RateLimit-Reset": "1796330000",
    }
    rl_resp.text = "API rate limit exceeded"
    monkeypatch.setattr(requests, "get", MagicMock(return_value=rl_resp))
    clear_github_status_cache()
    rl = fetch_github_releases(
        repo="riyawankhede/RodentSense-AI", token="", use_cache=False
    )
    assert rl.rate_limited is True
    assert rl.delivery_state == "Rate limited"
