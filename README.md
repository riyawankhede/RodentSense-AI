# RodentSense AI — MLOps, Continuous Integration & Continuous Deployment

RodentSense AI is a streamlined three-page Streamlit web application for New York City rodent infestation risk scoring and automated **Continuous Integration / Continuous Deployment (CI/CD)**. It connects to a production **SAS Viya Gradient Boosting** model (`v1.1`) via the **SAS Micro Analytic Service (MAS)** REST API, preserves **MLflow** experiment tracking, model versioning, and monitoring services in the backend, validates code through a **three-job GitHub Actions CI/CD workflow**, and automatically deploys validated changes through **Streamlit Community Cloud**.

---

## 1. Three-Page Streamlit Dashboard

1. **Project Overview (`views/overview.py`)**
   - Displays the project objective, Champion model (**Gradient Boosting**, operational cutoff `0.39`), deployment platform (**Streamlit Community Cloud**), application display version vs. verified commit SHA, a short system architecture, and a visible deployment demonstration label (`DEPLOYMENT_DEMO_LABEL` in `config.py`).
2. **Live Risk Prediction (`views/prediction.py`)**
   - Preserves the working SAS MAS live prediction flow: strict input validation, SAS-aligned 12-feature preprocessing, authenticated SAS MAS REST scoring (`POST /microanalyticScore/modules/rodentsense_ai_gb_v1/steps/score`), weighted risk score (`p_rodent_risk1`), and **High Risk** / **Low Risk** classification at the `0.39` threshold.
   - Displays an honest service-unavailable notice when SAS credentials or connectivity are absent; never fabricates predictions.
3. **CI/CD & Deployment (`views/cicd.py`)**
   - Queries the public GitHub REST API (with 60-second caching and rate-limit handling) to display:
     - **Pipeline Summary:** latest CI workflow status, run number, branch, commit SHA, commit message, and execution time.
     - **Pipeline Execution:** live per-job statuses (`Passed`, `Failed`, `Running`, `Queued`, `Skipped`, `Unavailable`) for all three CI/CD jobs (`CI & Quality Gates`, `Streamlit Smoke Testing`, `Automatic Production Promotion`).
     - **Deployment Information:** hosting platform, production branch (`main`), running app display version, verified running commit SHA (when available), latest production branch commit, honest deployment verification status (`Verified`, `Out of Sync`, `Unverified`, or `Unavailable`), direct GitHub Actions/Repository links, optional Live Application link (`LIVE_APP_URL`), and a **Refresh Status** button.

---

## 2. Project Directory Structure

```text
RodentSense-AI/
├── .github/
│   └── workflows/
│       ├── cicd.yml                      # Preserved SAS Viya batch pipeline static CI workflow
│       └── python-ci.yml                 # Three-job Python CI & Continuous Deployment workflow
├── .streamlit/
│   └── config.toml                       # Streamlit dark theme and server configuration
├── assets/
│   └── styles/
│       └── theme.css                     # Minimal responsive dashboard styling
├── data/
│   ├── sas_monitoring_snapshot.json      # Historical SAS Model Manager monitoring metrics
│   └── zip_freq_mapping.example.csv      # Public schema example for SAS ZIP frequency mapping
├── scripts/
│   ├── ci_smoke_test.py                  # Temporary Streamlit server health + 3-page AppTest check
│   └── demo_mlflow_versioning.py         # MLflow artifact download, @champion promotion & rollback demo
├── services/
│   ├── sas_api.py                        # Authenticated SAS Viya MAS REST API scoring client
│   ├── cicd_status.py                    # GitHub Actions, Jobs, Branch Head & build verification service
│   ├── model_registry.py                 # Dynamic MLflow experiment & model registry client
│   └── monitoring.py                     # Historical SAS & privacy-preserving live telemetry service
├── utils/
│   ├── validation.py                     # Strict input and SAS MAS output validation rules
│   ├── preprocessing.py                  # SAS-aligned 12-feature preprocessing & 0.39 threshold logic
│   └── quality_gates.py                  # Automated structure, ASTORE SHA-256, secret & metric gates
├── views/
│   ├── __init__.py                       # Minimal shared UI card, header, and status badge helpers
│   ├── overview.py                       # Page 1: Project Overview
│   ├── prediction.py                     # Page 2: Live Risk Prediction
│   └── cicd.py                           # Page 3: CI/CD & Deployment
├── tests/                                # Offline unit tests + opt-in live SAS MAS integration tests
├── 01_Data_Initialization.sas            # Preserved SAS Studio CI/CD pipeline step 1
├── 02_Data_Validation.sas                # Preserved SAS Studio CI/CD pipeline step 2
├── 03_Model_Scoring.sas                  # Preserved SAS Studio CI/CD pipeline step 3
├── 04_Prediction_Validation.sas          # Preserved SAS Studio CI/CD pipeline step 4
├── 05_Monitoring_Preparation.sas         # Preserved SAS Studio CI/CD pipeline step 5
├── track_sas_models.py                   # MLflow SAS experiment logging script
├── register_sas_model.py                 # MLflow SAS ASTORE registration script
├── verify_live_prediction.py             # CLI live SAS MAS scoring verification script
├── app.py                                # Main 3-page Streamlit application entrypoint
├── config.py                             # Central SAS, MLflow, GitHub, threshold & build constants
├── requirements.txt                      # Minimal Python dependencies
├── pytest.ini                            # Pytest configuration and integration marker
├── ruff.toml                             # Ruff linter configuration (Python 3.12)
├── .env.example                          # Environment variable template (no real secrets)
├── .gitignore                            # Excludes credentials, .astore, mlflow.db & private data
└── README.md                             # Project documentation
```

---

## 3. Branch Strategy & CI/CD Pipeline

### Branch Strategy
- **`feat/*`**: Feature development and isolated testing. Runs CI and Smoke Testing only; **never** promotes to production.
- **`develop`**: Trusted development/integration branch. Pushes to `develop` run CI and Smoke Testing; only when **both** succeed does Job 3 automatically promote the exact validated commit to `main`.
- **`main`**: Production deployment branch connected to **Streamlit Community Cloud**.

### Pipeline Flow (`.github/workflows/python-ci.yml`)
```text
Developer modifies code
  → Push to develop (or feat/* for testing)
  → Job 1: CI & Quality Gates
  → Job 2: Streamlit Smoke Testing (3 pages)
  → Job 3: Automatic Production Promotion (develop push only, after Jobs 1 & 2 pass)
  → main branch updated with exact validated commit
  → Streamlit Community Cloud detects main update & automatically redeploys
```

### Three Workflow Jobs
1. **Job 1 — `ci-and-quality-gates` (`1. CI & Quality Gates`)**
   - Runs on Python 3.12: dependency installation (`--no-cache-dir`), `pip check`, Ruff linting, project structure validation, offline Pytest (`-m "not integration"`) with coverage (`coverage.xml`) and JSON report (`ci_pytest_report.json`), ASTORE integrity check (where present), credential leakage scan, MLOps quality gates (`utils.quality_gates --ci`), and test report artifact upload.
2. **Job 2 — `streamlit-smoke-test` (`2. Streamlit Smoke Testing`, `needs: ci-and-quality-gates`)**
   - Executes `scripts/ci_smoke_test.py` to launch a temporary Streamlit server on `127.0.0.1:8501`, verify `/_stcore/health` (`HTTP 200 ok`) and `/` (`HTTP 200`), render all **3 dashboard pages** via Streamlit `AppTest` with zero runtime exceptions, and stop the server cleanly.
3. **Job 3 — `promote-to-production` (`3. Automatic Production Promotion`)**
   - Depends on **both** `ci-and-quality-gates` and `streamlit-smoke-test`.
   - Restricted strictly to `github.event_name == 'push' && github.ref == 'refs/heads/develop'` (feature branches and untrusted pull requests can never trigger promotion).
   - Uses minimum required permissions (`contents: write` granted only to Job 3; workflow default remains `contents: read`).
   - Serialized via `concurrency` (`group: production-promotion-main`, `cancel-in-progress: false`) to prevent race conditions.
   - Checks out and fast-forwards `main` strictly to the **exact tested commit SHA** (`${{ github.sha }}`) using `git merge --ff-only`; rejects divergent branches instead of creating untested merge commits, prevents older runs from overwriting newer `main` commits, never force-pushes, and fails honestly if GitHub rejects the push.
   - Uses GitHub's built-in `GITHUB_TOKEN`, which prevents recursive workflow triggering.

---

## 4. Streamlit Community Cloud Deployment

1. Connect Streamlit Community Cloud to repository `riyawankhede/RodentSense-AI`, branch **`main`**, entrypoint **`app.py`**.
2. Optionally set `LIVE_APP_URL` in Streamlit Community Cloud Secrets to display a direct link to the hosted app on Page 3.
3. **Honest Stage Separation:**
   - **GitHub Actions CI Success** confirms code quality, unit tests, and 3-page smoke checks passed.
   - **Automatic Production Promotion** confirms the validated commit was pushed to `main`.
   - **Streamlit Community Cloud Deployment** happens independently when Streamlit Cloud detects the `main` branch update and rebuilds the container.
   - **Deployment Verification Status** on Page 3 compares the verified running commit SHA (when available) against the latest `main` commit from GitHub, reporting `Unverified` rather than fabricating success when the runtime commit SHA cannot be verified.

---

## 5. Preserved MLOps Integration

Removing application release archives does **not** remove ML model versioning or MLOps governance:
- **SAS Viya & MAS API:** Production Gradient Boosting model (`v1.1`, cutoff `0.39`, MAS module `rodentsense_ai_gb_v1`), local ASTORE SHA-256 integrity verification (`utils/quality_gates.py`), and preserved SAS Studio pipeline scripts (`01_Data_Initialization.sas`–`05_Monitoring_Preparation.sas`) validated by `.github/workflows/cicd.yml`.
- **MLflow Model Registry & Versioning:** Preserved locally (`mlflow.db`, `services/model_registry.py`, `scripts/demo_mlflow_versioning.py`, `track_sas_models.py`, `register_sas_model.py`) with dynamic `@champion` alias resolution and rollback demonstration.
- **Monitoring Backend:** Preserved in `services/monitoring.py` and `data/sas_monitoring_snapshot.json` (historical SAS Model Manager drift metrics + privacy-preserving local live prediction telemetry).

---

## 6. Local Execution & Validation (Windows PowerShell, Python 3.12)

### Activate Environment & Launch Dashboard
```powershell
cd "C:\Users\Riya wankhede\Downloads\RodentSense-MLOps"
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```
Open `http://localhost:8501`.

### Run Full Local CI Validation
```powershell
python -m pip check
python -m ruff check app.py config.py services utils views tests scripts
python -m pytest tests/ -v -m "not integration" --cov=services --cov=utils --cov-report=term-missing --cov-report=xml:coverage.xml --json-report --json-report-file=ci_pytest_report.json
python -m utils.quality_gates --ci --pytest-report ci_pytest_report.json
python scripts/ci_smoke_test.py --port 8501 --timeout 45
```

### Optional: Local MLflow Server & Live SAS MAS Verification
```powershell
# Start local MLflow tracking server & run versioning/rollback demo
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001 --workers 1
python scripts/demo_mlflow_versioning.py --demo-promote-and-rollback

# Authenticate SAS CLI (session memory only — never commit or print tokens)
& "$env:USERPROFILE\sas-cli\sas-viya.exe" auth loginCode
$creds = Get-Content "$env:USERPROFILE\.sas\credentials.json" -Raw | ConvertFrom-Json
$env:SAS_ACCESS_TOKEN = $creds.Default.'access-token'
$env:RUN_SAS_INTEGRATION_TESTS = "1"
Remove-Variable creds
python -m pytest tests/test_sas_integration.py -v
```

---

## 7. Evaluation Demonstrations (Failure & Success)

### Failure Demonstration (Blocks Production)
1. Create an isolated feature branch: `git checkout -b feat/demo-ci-failure develop`
2. Introduce a single intentional lint error in a non-production file (e.g., an undefined variable in `views/overview.py`), commit, and push to `origin feat/demo-ci-failure`.
3. Observe in GitHub Actions (and on Page 3):
   - **Job 1 (`CI & Quality Gates`)** fails at Ruff linting (`F821 Undefined name`).
   - **Job 2 (`Streamlit Smoke Testing`)** and **Job 3 (`Automatic Production Promotion`)** are **Skipped**.
   - Production branch `main` and the live Streamlit Cloud app remain untouched and online.
4. Delete or revert the demonstration branch (`git checkout develop && git branch -D feat/demo-ci-failure`).

### Success Demonstration (Automatic Continuous Deployment)
1. On `develop`, update `DEPLOYMENT_DEMO_LABEL` in `config.py` (for example, `"Deployment Demo Label: Build v1.1.1 — Live CD Demo"`).
2. Commit and push to `origin develop`.
3. Observe in GitHub Actions:
   - **Job 1 (`CI & Quality Gates`)**: **Passed**
   - **Job 2 (`Streamlit Smoke Testing`)**: **Passed** (all 3 pages verified)
   - **Job 3 (`Automatic Production Promotion`)**: **Passed** (exact validated commit promoted to `main`)
4. Observe Streamlit Community Cloud automatically pulling the updated `main` branch and rendering the new `DEPLOYMENT_DEMO_LABEL` on Page 1.

---

## 8. Security & Actual Limitations

- **Private Assets Never Committed:** `.env`, `.sas/credentials.json`, `.streamlit/secrets.toml`, `sas_model/*.astore`, `mlflow.db`, `mlartifacts/`, `Leave it at the default setting/`, `data/zip_freq_mapping.csv`, and `data/live_prediction_log.jsonl` remain local-only and excluded via `.gitignore`.
- **Cloud Prediction Credentials:** Live SAS MAS scoring on Streamlit Community Cloud requires valid runtime SAS credentials and a verified `zip_freq_enc`; otherwise Page 2 displays an honest service-unavailable notice.
- **GitHub Branch Protection & `GITHUB_TOKEN`:** If strict branch protection on `main` blocks direct pushes from `GITHUB_TOKEN`, Job 3 will fail honestly until either `github-actions[bot]` / workflow push is permitted via GitHub Rulesets or a `develop → main` auto-merge PR workflow is configured.
- **GitHub Public API Quota:** Unauthenticated requests share a 60 requests/hour IP quota; Page 3 caches responses for 60 seconds and reports rate limits cleanly.
- **Streamlit Cloud Build Visibility:** Streamlit Community Cloud does not expose a public deployment-status webhook API; therefore Page 3 verifies deployment only when the runtime exposes a verifiable Git commit SHA and otherwise reports `Unverified`.
