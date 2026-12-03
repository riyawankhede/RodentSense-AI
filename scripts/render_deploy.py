"""CI-gated Render deployment, commit verification, health-check, and rollback controller.

Uses the official Render REST API (v1) over HTTPS (TLS verified).
Never prints or exposes RENDER_API_KEY or any secret values.

Commands:
    python scripts/render_deploy.py deploy --commit <sha>
    python scripts/render_deploy.py rollback [--deploy-id <dep-...>]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import requests

RENDER_API_BASE = "https://api.render.com/v1"
TERMINAL_DEPLOY_STATES = frozenset(
    {
        "live",
        "build_failed",
        "update_failed",
        "canceled",
        "pre_deploy_failed",
        "deactivated",
    }
)


class RenderDeployError(RuntimeError):
    """Raised when Render deployment, verification, or rollback fails."""


@dataclass
class DeployOutcome:
    """Structured outcome of a CI-gated Render deployment."""

    deploy_id: str
    status: str
    deployed_commit: str | None
    previous_live_deploy_id: str | None
    health_ok: bool
    health_url: str | None
    rolled_back: bool = False
    rollback_deploy_id: str | None = None
    message: str = ""


class RenderDeployClient:
    """Minimal, audited Render REST API client for native Python CD."""

    def __init__(
        self,
        api_key: str,
        service_id: str,
        service_url: str | None = None,
        timeout: int = 20,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise RenderDeployError("RENDER_API_KEY is required.")
        if not service_id or not service_id.strip():
            raise RenderDeployError("RENDER_SERVICE_ID is required.")

        self._api_key = api_key.strip()
        self.service_id = service_id.strip()
        self.service_url = service_url.rstrip("/") if service_url else None
        self.timeout = int(timeout)
        self._session = session or requests.Session()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "RodentSense-AI-CD",
        }

    def list_deploys(self, limit: int = 5) -> list[dict[str, Any]]:
        """List recent deploys for the Render service."""
        url = f"{RENDER_API_BASE}/services/{self.service_id}/deploys?limit={limit}"
        resp = self._session.get(
            url, headers=self._headers(), timeout=self.timeout, verify=True
        )
        if resp.status_code >= 400:
            raise RenderDeployError(
                f"Failed to list Render deploys (HTTP {resp.status_code})."
            )
        raw = resp.json()
        if not isinstance(raw, list):
            return []
        deploys: list[dict[str, Any]] = []
        for item in raw:
            if isinstance(item, dict) and isinstance(item.get("deploy"), dict):
                deploys.append(item["deploy"])
            elif isinstance(item, dict):
                deploys.append(item)
        return deploys

    def find_latest_live_deploy_id(
        self, exclude_deploy_id: str | None = None
    ) -> str | None:
        """Find the most recent live deploy ID suitable for safe rollback."""
        for dep in self.list_deploys(limit=10):
            dep_id = dep.get("id")
            if (
                dep_id
                and dep_id != exclude_deploy_id
                and str(dep.get("status", "")).lower() == "live"
            ):
                return str(dep_id)
        return None

    def trigger_deploy(
        self, commit_sha: str | None = None, clear_cache: bool = False
    ) -> dict[str, Any]:
        """Trigger a Render deploy via REST API (optionally pinned to a commit SHA)."""
        url = f"{RENDER_API_BASE}/services/{self.service_id}/deploys"
        payload: dict[str, Any] = {
            "clearCache": "clear" if clear_cache else "do_not_clear"
        }
        if commit_sha:
            payload["commitId"] = commit_sha.strip()

        resp = self._session.post(
            url,
            json=payload,
            headers=self._headers(),
            timeout=self.timeout,
            verify=True,
        )
        if resp.status_code >= 400:
            raise RenderDeployError(
                f"Failed to trigger Render deploy (HTTP {resp.status_code})."
            )
        data = resp.json()
        if isinstance(data, dict) and isinstance(data.get("deploy"), dict):
            return data["deploy"]
        if isinstance(data, dict):
            return data
        raise RenderDeployError("Unexpected Render trigger_deploy response format.")

    def get_deploy(self, deploy_id: str) -> dict[str, Any]:
        """Retrieve current status and commit metadata for a specific deploy."""
        url = f"{RENDER_API_BASE}/services/{self.service_id}/deploys/{deploy_id}"
        resp = self._session.get(
            url, headers=self._headers(), timeout=self.timeout, verify=True
        )
        if resp.status_code >= 400:
            raise RenderDeployError(
                f"Failed to fetch Render deploy '{deploy_id}' (HTTP {resp.status_code})."
            )
        data = resp.json()
        if isinstance(data, dict) and isinstance(data.get("deploy"), dict):
            return data["deploy"]
        if isinstance(data, dict):
            return data
        raise RenderDeployError("Unexpected Render get_deploy response format.")

    def wait_for_deploy(
        self,
        deploy_id: str,
        poll_interval_seconds: int = 10,
        max_wait_seconds: int = 600,
    ) -> dict[str, Any]:
        """Poll a Render deploy until it reaches a terminal state or times out."""
        deadline = time.monotonic() + max_wait_seconds
        last_status = "unknown"
        while True:
            dep = self.get_deploy(deploy_id)
            status = str(dep.get("status", "unknown")).lower()
            if status != last_status:
                print(f"[RENDER] Deploy {deploy_id} status: {status}")
                last_status = status
            if status in TERMINAL_DEPLOY_STATES:
                return dep
            if time.monotonic() >= deadline:
                raise RenderDeployError(
                    f"Timed out waiting for Render deploy '{deploy_id}' "
                    f"(last status: {status})."
                )
            time.sleep(poll_interval_seconds)

    def check_health(
        self,
        health_path: str = "/_stcore/health",
        retries: int = 6,
        retry_delay_seconds: int = 15,
    ) -> tuple[bool, str]:
        """Probe the hosted Streamlit health endpoint with cold-start retry."""
        if not self.service_url:
            return False, "RENDER_SERVICE_URL is not configured."

        health_url = f"{self.service_url}/{health_path.lstrip('/')}"
        last_detail = "No attempt executed."
        for attempt in range(1, retries + 1):
            try:
                resp = self._session.get(
                    health_url,
                    timeout=self.timeout,
                    verify=True,
                )
                body = (resp.text or "").strip().lower()
                if resp.status_code == 200 and ("ok" in body or body == ""):
                    print(
                        f"[HEALTH] PASSED ({health_url}) -> HTTP {resp.status_code} ({body or 'ok'})"
                    )
                    return True, f"HTTP {resp.status_code} ({body or 'ok'})"
                last_detail = f"HTTP {resp.status_code}: {body[:80]}"
            except requests.RequestException as exc:
                last_detail = f"{type(exc).__name__}: {exc}"

            print(
                f"[HEALTH] Attempt {attempt}/{retries} failed ({last_detail}); retrying..."
            )
            if attempt < retries:
                time.sleep(retry_delay_seconds)

        return False, last_detail

    def trigger_rollback(self, target_deploy_id: str) -> dict[str, Any]:
        """Invoke Render's official rollback API to restore a prior live deploy."""
        url = f"{RENDER_API_BASE}/services/{self.service_id}/rollback"
        resp = self._session.post(
            url,
            json={"deployId": target_deploy_id},
            headers=self._headers(),
            timeout=self.timeout,
            verify=True,
        )
        if resp.status_code >= 400:
            raise RenderDeployError(
                f"Failed to trigger Render rollback to '{target_deploy_id}' "
                f"(HTTP {resp.status_code})."
            )
        data = resp.json()
        if isinstance(data, dict) and isinstance(data.get("deploy"), dict):
            return data["deploy"]
        if isinstance(data, dict):
            return data
        raise RenderDeployError("Unexpected Render rollback response format.")

    @staticmethod
    def extract_commit_sha(deploy_obj: dict[str, Any]) -> str | None:
        """Extract the commit SHA from a Render deploy object."""
        commit = deploy_obj.get("commit")
        if isinstance(commit, dict) and commit.get("id"):
            return str(commit["id"])
        if deploy_obj.get("commitId"):
            return str(deploy_obj["commitId"])
        return None

    def deploy_and_verify(
        self,
        expected_commit: str | None = None,
        poll_interval_seconds: int = 10,
        max_wait_seconds: int = 600,
        health_retries: int = 6,
        health_retry_delay_seconds: int = 15,
    ) -> DeployOutcome:
        """Full CI-gated deployment flow: capture baseline, deploy, verify SHA + health, rollback on failure."""
        previous_live_id = self.find_latest_live_deploy_id()
        print(f"[RENDER] Previous live deploy ID (rollback target): {previous_live_id or 'None'}")

        created = self.trigger_deploy(commit_sha=expected_commit)
        deploy_id = str(created.get("id") or "")
        if not deploy_id:
            raise RenderDeployError("Render API did not return a deploy ID.")

        print(f"[RENDER] Triggered deploy ID: {deploy_id}")
        final_dep = self.wait_for_deploy(
            deploy_id,
            poll_interval_seconds=poll_interval_seconds,
            max_wait_seconds=max_wait_seconds,
        )
        final_status = str(final_dep.get("status", "unknown")).lower()
        deployed_sha = self.extract_commit_sha(final_dep)

        if final_status != "live":
            return DeployOutcome(
                deploy_id=deploy_id,
                status=final_status,
                deployed_commit=deployed_sha,
                previous_live_deploy_id=previous_live_id,
                health_ok=False,
                health_url=(
                    f"{self.service_url}/_stcore/health" if self.service_url else None
                ),
                message=(
                    f"Render deploy {deploy_id} ended in status '{final_status}'. "
                    "Render automatically preserved the previous live instance if one existed."
                ),
            )

        # Verify deployed commit SHA matches expected commit
        if expected_commit and deployed_sha and not deployed_sha.startswith(expected_commit[:8]):
            raise RenderDeployError(
                f"Deployed commit mismatch: expected {expected_commit[:8]}, got {deployed_sha[:8]}."
            )

        # Active health check against hosted Streamlit service
        health_ok, health_detail = self.check_health(
            retries=health_retries,
            retry_delay_seconds=health_retry_delay_seconds,
        )
        health_url = f"{self.service_url}/_stcore/health" if self.service_url else None

        if health_ok:
            return DeployOutcome(
                deploy_id=deploy_id,
                status="live",
                deployed_commit=deployed_sha or expected_commit,
                previous_live_deploy_id=previous_live_id,
                health_ok=True,
                health_url=health_url,
                message=(
                    f"Deploy {deploy_id} is LIVE (commit {(deployed_sha or expected_commit or 'N/A')[:8]}) "
                    f"and passed health check ({health_detail})."
                ),
            )

        # Automatic safe rollback when post-deploy health check fails
        rolled_back = False
        rollback_id: str | None = None
        if previous_live_id:
            print(
                f"[ROLLBACK] Health check failed ({health_detail}). "
                f"Initiating rollback to previous live deploy {previous_live_id}..."
            )
            rb_created = self.trigger_rollback(previous_live_id)
            rollback_id = str(rb_created.get("id") or "")
            if rollback_id:
                rb_final = self.wait_for_deploy(
                    rollback_id,
                    poll_interval_seconds=poll_interval_seconds,
                    max_wait_seconds=max_wait_seconds,
                )
                rolled_back = str(rb_final.get("status", "")).lower() == "live"

        return DeployOutcome(
            deploy_id=deploy_id,
            status="health_check_failed",
            deployed_commit=deployed_sha,
            previous_live_deploy_id=previous_live_id,
            health_ok=False,
            health_url=health_url,
            rolled_back=rolled_back,
            rollback_deploy_id=rollback_id,
            message=(
                f"Post-deploy health check failed ({health_detail}). "
                f"Rollback {'succeeded' if rolled_back else 'failed/unavailable'} "
                f"(target={previous_live_id}, rollback_deploy={rollback_id})."
            ),
        )


def _append_github_summary(lines: list[str]) -> None:
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    try:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CI-gated Render deployment and rollback controller."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dep = sub.add_parser("deploy", help="Trigger deploy, verify SHA and health, rollback if unhealthy.")
    p_dep.add_argument("--commit", default=os.getenv("GITHUB_SHA"), help="Expected Git commit SHA.")

    p_rb = sub.add_parser("rollback", help="Roll back to a specific or previous live Render deploy.")
    p_rb.add_argument("--deploy-id", default=None, help="Specific Render deploy ID to restore.")

    args = parser.parse_args(argv)

    api_key = os.getenv("RENDER_API_KEY", "")
    service_id = os.getenv("RENDER_SERVICE_ID", "")
    service_url = os.getenv("RENDER_SERVICE_URL", "")

    client = RenderDeployClient(
        api_key=api_key,
        service_id=service_id,
        service_url=service_url or None,
    )

    if args.command == "deploy":
        outcome = client.deploy_and_verify(expected_commit=args.commit)
        print(f"[RESULT] {outcome.message}")
        _append_github_summary(
            [
                "## Render Native Python Deployment Report",
                f"- **Deploy ID:** `{outcome.deploy_id}`",
                f"- **Status:** `{outcome.status}`",
                f"- **Deployed Commit SHA:** `{outcome.deployed_commit or 'N/A'}`",
                f"- **Health Check ({outcome.health_url or 'N/A'}):** `{'PASSED' if outcome.health_ok else 'FAILED'}`",
                f"- **Previous Live Deploy (Rollback Target):** `{outcome.previous_live_deploy_id or 'None'}`",
                f"- **Rollback Triggered:** `{outcome.rolled_back}` (`{outcome.rollback_deploy_id or 'N/A'}`)",
            ]
        )
        return 0 if (outcome.status == "live" and outcome.health_ok) else 1

    # Rollback subcommand
    target_id = args.deploy_id
    if not target_id:
        deploys = client.list_deploys(limit=10)
        live_ids = [
            str(d["id"])
            for d in deploys
            if d.get("id") and str(d.get("status", "")).lower() in ("live", "deactivated")
        ]
        if len(live_ids) < 2:
            raise RenderDeployError(
                "No prior historical deploy ID available for rollback (Render Free tier retains last 2 deploys)."
            )
        target_id = live_ids[1]

    print(f"[ROLLBACK] Rolling back service {service_id} to deploy {target_id}...")
    rb = client.trigger_rollback(target_id)
    rb_id = str(rb.get("id") or "")
    final_rb = client.wait_for_deploy(rb_id)
    rb_status = str(final_rb.get("status", "unknown")).lower()
    health_ok, health_detail = client.check_health()
    print(f"[ROLLBACK] Status={rb_status} | Health={health_ok} ({health_detail})")
    _append_github_summary(
        [
            "## Render Rollback Report",
            f"- **Target Historical Deploy ID:** `{target_id}`",
            f"- **Rollback Deploy ID:** `{rb_id}`",
            f"- **Status:** `{rb_status}`",
            f"- **Post-Rollback Health Check:** `{'PASSED' if health_ok else 'FAILED'}` ({health_detail})",
        ]
    )
    return 0 if (rb_status == "live" and health_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
