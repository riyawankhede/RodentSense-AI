"""Temporary Streamlit health-check and 6-page smoke test for GitHub Actions CI.

Starts Streamlit briefly on localhost (127.0.0.1:8501), verifies:
1. HTTP 200 `ok` from `/_stcore/health`
2. HTTP 200 response from `/`
3. Zero exceptions across all 6 application pages via Streamlit AppTest
Then cleanly terminates the temporary process.

Note: This is temporary CI verification on the runner, NOT permanent hosting.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
PAGES = [
    "Project Overview",
    "Live Risk Prediction",
    "Model Performance",
    "Model Registry & Versioning",
    "Model Monitoring",
    "MLOps & CI/CD",
]


def wait_for_health(base_url: str, timeout_seconds: int = 45) -> str:
    """Poll Streamlit `/_stcore/health` until HTTP 200 ok or timeout."""
    health_url = f"{base_url.rstrip('/')}/_stcore/health"
    deadline = time.monotonic() + timeout_seconds
    last_err = "Not yet checked"

    while time.monotonic() < deadline:
        try:
            resp = requests.get(health_url, timeout=3)
            body = (resp.text or "").strip()
            if resp.status_code == 200 and body.lower() == "ok":
                return f"HTTP {resp.status_code} ({body})"
            last_err = f"HTTP {resp.status_code}: {body[:80]}"
        except requests.RequestException as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(1.5)

    raise RuntimeError(
        f"Streamlit health endpoint {health_url} did not become healthy within "
        f"{timeout_seconds}s (last status: {last_err})."
    )


def verify_root_page(base_url: str) -> str:
    """Verify the Streamlit root HTTP endpoint responds with HTTP 200."""
    resp = requests.get(base_url, timeout=10)
    if resp.status_code != 200:
        raise RuntimeError(
            f"Streamlit root page {base_url} returned HTTP {resp.status_code}."
        )
    return f"HTTP {resp.status_code} ({len(resp.text)} bytes)"


def run_six_page_apptest(app_path: Path) -> None:
    """Render all 6 Streamlit pages via AppTest and assert zero exceptions."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(app_path), default_timeout=25)
    at.run()
    if at.exception:
        raise RuntimeError(f"Page 1 (Project Overview) raised exception: {at.exception}")
    print("[SMOKE] Page 1 (Project Overview): PASSED")

    for page_name in PAGES[1:]:
        at.sidebar.radio[0].set_value(page_name).run()
        if at.exception:
            raise RuntimeError(f"Page '{page_name}' raised exception: {at.exception}")
        print(f"[SMOKE] Page ({page_name}): PASSED")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run temporary Streamlit health check and 6-page smoke verification."
    )
    parser.add_argument("--port", type=int, default=8501, help="Temporary localhost port.")
    parser.add_argument("--timeout", type=int, default=45, help="Startup wait timeout in seconds.")
    parser.add_argument(
        "--skip-apptest",
        action="store_true",
        help="Skip AppTest page traversal and run HTTP health checks only.",
    )
    args = parser.parse_args(argv)

    app_path = BASE_DIR / "app.py"
    base_url = f"http://127.0.0.1:{args.port}"

    env = os.environ.copy()
    env.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(args.port),
        "--server.address",
        "127.0.0.1",
        "--server.headless",
        "true",
    ]
    print(f"[SMOKE] Starting temporary Streamlit process on {base_url} (CI verification only)...")
    proc = subprocess.Popen(
        cmd,
        cwd=str(BASE_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        health_status = wait_for_health(base_url, timeout_seconds=args.timeout)
        print(f"[SMOKE] Health endpoint ({base_url}/_stcore/health): PASSED — {health_status}")

        root_status = verify_root_page(base_url)
        print(f"[SMOKE] Root endpoint ({base_url}/): PASSED — {root_status}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        print("[SMOKE] Stopped temporary Streamlit process cleanly.")

    if not args.skip_apptest:
        run_six_page_apptest(app_path)

    print("[SMOKE] ALL STREAMLIT HEALTH AND 6-PAGE SMOKE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
