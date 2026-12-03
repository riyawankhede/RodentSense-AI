# RodentSense AI — Intelligent Rodent Infestation Prediction & Urban Risk Monitoring System

An end-to-end Data Science, MLOps, and Streamlit urban analytics platform built around a production **SAS Viya Gradient Boosting** champion model (`v1.1`), integrating **SAS Micro Analytic Service (MAS)** live REST scoring, **SAS Model Manager** historical drift monitoring, **SAS Studio** automated batch CI/CD flows, **MLflow 3.9.0** model governance, **Pytest** automated testing & quality gates, and **GitHub Actions** CI (without Docker).

---

## 1. Project Overview & Problem Statement

Urban rodent infestations pose ongoing public health, sanitation, and infrastructure risks across New York City. Because municipal inspection resources are finite, **RodentSense AI** prioritizes inspection targets using geospatial, seasonal, and longitudinal property risk signals derived from historical NYC rodent inspection records.

> **Operational & Statistical Disclaimers**
> - **Inspection Prioritization Only:** RodentSense AI supports inspection prioritization and **does not replace physical field inspections**.
> - **Weighted Risk Score:** The model output `p_rodent_risk1` is a **class-weighted Gradient Boosting risk score** — it must **not** be described as a calibrated real-world infestation probability.
> - **Historical Modeling Window (`2009–2019`):** Trained chronologically on **2009–2016**, validated on **2017**, and tested on **2018–2019**. Predictions for dates outside `2009–2019` represent **temporal extrapolation** (`year_norm` is intentionally not clipped to `1.0`) and require caution.

---

## 2. Dataset & Completed SAS Viya Data Science Workflow

- **Source Dataset:** `ACADEMIC.NYC_RODENT_INSPECTIONS` (SAS Viya)
- **Original Scale:** `1,727,118` records, `20` variables
- **ML-Ready Dataset:** `1,092,785` records (`2009–2019`), target `RODENT_RISK` (`0` = Passed Inspection, `1` = Active Rat Signs)
- **Duplicate Check:** Duplicate detection performed — **zero duplicate groups detected**

| Partition | SAS Code | Period | Records | Share |
|---|---:|---|---:|---:|
| Training | `1` | 2009–2016 | 680,452 | 62.3% |
| Validation | `0` | 2017 | 156,002 | 14.3% |
| Testing | `2` | 2018–2019 | 256,331 | 23.5% |

**Completed Preprocessing & Statistical Analysis (SAS Viya — Preserved, Not Retrained in Python):**
- Missing value treatment (training medians: lat `40.7880407`, lon `-73.9320573`) & outlier detection/flagging
- Univariate, bivariate, and multivariate EDA (Pearson, Spearman, Chi-square, Cramér's V)
- Property ID reconstruction & leakage-free historical property risk engineering (`property_hist_risk`, `property_prev_count`, `property_prev_rat_cases`, `previous_result`, `days_since_last_inspection`)
- One-hot encoding (`borough_brooklyn`, `borough_manhattan`), cyclical encoding (`month_cos`), official training ZIP frequency encoding (`zip_freq_enc`, 184 ZIP codes summing to ~1.0), min-max normalization (`latitude_norm`, `longitude_norm`, `year_norm`), and class weighting

---

## 3. Model Comparison, Champion Selection & Threshold Optimization

Five algorithms were trained and evaluated in **SAS Model Studio** on the **2017 Validation Partition** (`156,002` records, default `0.50` threshold):

| Model | Validation Accuracy | AUC | KS | ASE | Lift Top 10% | Role |
|---|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.7832 | 0.7686 | 0.4228 | 0.1810 | 3.6819 | Challenger |
| Decision Tree | 0.7908 | 0.7526 | 0.4229 | 0.1894 | 3.7503 | Challenger |
| Forest | 0.6874 | 0.7816 | 0.4237 | 0.2054 | 3.7055 | Challenger |
| **Gradient Boosting** | **0.8767** | **0.7817** | **0.4356** | **0.1210** | **3.7995** | **Champion** |
| Neural Network | 0.8057 | 0.7688 | 0.4298 | 0.1908 | 3.6617 | Challenger |

- **Champion Selection:** **Gradient Boosting** (6 trees, max depth 4, learning rate 0.1, subsampling 0.5) was selected by **Validation KS (`0.4356`)** while also achieving the best Validation AUC (`0.7817`), Accuracy (`0.8767`), lowest ASE (`0.1210`), and highest Top-10% Lift (`3.7995`).
- **Operational Threshold Optimization (`0.39`):** Optimized on validation data and applied **externally** (`>= 0.39` → **High Risk**, `< 0.39` → **Low Risk**), kept clearly distinct from SAS's built-in `0.50` classification (`em_classification`).
- **Testing Partition Results (`2018–2019`, `256,331` records @ `0.39` threshold):**
  - Accuracy: **85.36%** | Precision: **42.83%** | Recall: **49.05%** | Specificity: **90.58%** | F1-score: **45.73%**
  - Confusion Matrix: TN `202,997` | FP `21,102` | FN `16,421` | TP `15,811`

---

## 4. Existing SAS Viya Deployment & SAS CI/CD Pipeline (Preserved)

- **SAS Viya Host:** `https://vfl-050.engage.sas.com`
- **Published MAS Module:** `RodentSense_AI_GB_V1` (Module ID: `rodentsense_ai_gb_v1`, MAS `2.0`)
- **Scoring Endpoint:** `POST /microanalyticScore/modules/rodentsense_ai_gb_v1/steps/score`
- **Schema Endpoint:** `GET /microanalyticScore/modules/rodentsense_ai_gb_v1/steps` (12 ordered decimal inputs, 7 outputs)
- **SAS Studio CI/CD Flow (`RodentSense_AI_CICD.flw`) & Repository Scripts (Preserved in `riyawankhede/RodentSense-AI`):**
  1. `01_Data_Initialization.sas`
  2. `02_Data_Validation.sas`
  3. `03_Model_Scoring.sas`
  4. `04_Prediction_Validation.sas`
  5. `05_Monitoring_Preparation.sas`
  - Existing SAS GitHub Actions workflow `.github/workflows/cicd.yml` (static validation) is preserved untouched alongside `.github/workflows/python-ci.yml`.

---

## 5. MLflow Tracking & Independent Model Version Governance

- **Local MLflow Server:** `http://127.0.0.1:5001` (`sqlite:///mlflow.db`)
- **Experiment:** `RodentSense_AI` | **Registered Model:** `RodentSense_GradientBoosting` | **Alias:** `@champion`
- **Verified ASTORE Artifact:** `sas_model/RodentSense_GB_V1.astore` (`18,821` bytes, SHA-256 `5b8122423094b3a2c22e55450df77666de0b00ffb3d80f0ccf37cfbc30d8bda3`, requires SAS runtime — never loaded with `pickle`/`pyfunc`)

> **Governance Separation Rule:** Three independent version numbers are tracked explicitly:
> 1. **SAS Model Manager Version:** `1.1`
> 2. **MLflow Registered Model Version:** dynamically resolved via `@champion`
> 3. **SAS MAS Deployed Module Version:** `2.0` (`rodentsense_ai_gb_v1`)
>
> Promoting or rolling back the MLflow `@champion` alias does **not** alter the live SAS MAS scoring model.

---

## 6. Monitoring & Drift Detection

1. **Historical SAS Model Manager Monitoring (`2009–2019`, `1,092,785` records):**
   - Stored in `data/sas_monitoring_snapshot.json` across 4 periods (`2009–2016 Baseline`, `2017`, `2018`, `2019`).
   - Observed ROC AUC `0.772–0.792`, peak KS `0.4622`, max Output PSI `0.629` (Red out-of-bounds alerts in 2017–2019), significant input drift (`YEAR_NORM`, `PROPERTY_PREV_COUNT`, `MONTH_COS`), and `17` FCI alerts — with no sustained decline in discrimination.
2. **Live Production Monitoring (Privacy-Preserving Local Telemetry):**
   - Live scoring events from Page 2 are appended to `data/live_prediction_log.jsonl` (gitignored) recording **only** timestamp, deployed model identity, risk score, operational classification, API success/failure, response latency, and SAS warning flag (zero tokens or property PII).
   - Live drift calculations are withheld until at least `30` valid observations are logged, and production accuracy/precision/recall/F1 are never fabricated without actual post-inspection ground-truth outcomes.

---

## 7. Local Setup, Secure Authentication & Commands (Windows PowerShell, Python 3.12, No Docker)

### 7.1 Activate Existing Virtual Environment & Install Dependencies
```powershell
cd "C:\Users\Riya wankhede\RodentSense-MLOps"
.\.venv\Scripts\Activate.ps1
python -m pip install --no-cache-dir -r requirements.txt
```

### 7.2 Secure SAS Viya Authentication (Never Print or Commit Tokens)
```powershell
# Authenticate via official SAS Viya CLI (one-time per session)
& "C:\Users\Riya wankhede\sas-cli\sas-viya.exe" auth loginCode

# Refresh an expired short-lived access token via official SAS CLI (when refresh token is valid):
& "$env:USERPROFILE\sas-cli\sas-viya.exe" job requests list --limit 1

# Load short-lived access token into current PowerShell session memory only
$creds = Get-Content "$env:USERPROFILE\.sas\credentials.json" -Raw | ConvertFrom-Json
$env:SAS_ACCESS_TOKEN = $creds.Default.'access-token'
$env:RUN_SAS_INTEGRATION_TESTS = "1"
Remove-Variable creds
```

**Public GitHub Actions Integration (`riyawankhede/RodentSense-AI`):**
- Streamlit Page 6 queries the **unauthenticated public GitHub REST API** automatically (no PAT required) with **60-second TTL caching** and explicit `HTTP 403/429` rate-limit handling.
- Optionally set a read-only `GITHUB_TOKEN` in `.env` or `.streamlit/secrets.toml` to raise the GitHub API quota from `60` to `5,000` requests/hour. Never commit `.env` or secrets.

### 7.3 Start Existing Local MLflow Server
```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001 --workers 1
```

### 7.4 Run Automated Tests, Reports & Quality Gates
```powershell
# Offline unit tests (same scope as GitHub Actions CI: 101 offline unit tests)
python -m pytest tests/ -v -m "not integration"

# Full local suite (102 tests: 101 offline unit + 1 live authenticated SAS MAS integration) + JSON report
python -m pytest tests/ -v --json-report --json-report-file=data/latest_pytest_report.json

# Run all 5 MLOps quality gates (structure, ASTORE SHA-256, secret scan, thresholds, test report)
python -m utils.quality_gates --pytest-report data/latest_pytest_report.json

# Optional: Demonstrate dynamic MLflow versioning (artifact download + controlled v2 promotion/rollback)
python scripts/demo_mlflow_versioning.py --demo-promote-and-rollback
```

### 7.5 Launch Streamlit Application
```powershell
python -m streamlit run app.py
```
Open `http://localhost:8501`.

---

## 8. Final CI/CD Architecture — GitHub Actions Continuous Integration & Continuous Delivery (No Docker)

RodentSense AI implements **GitHub Actions-only CI and Continuous Delivery** (no Docker, no Render/Railway/Streamlit Cloud, and no self-hosted runners).

### 8.1 Continuous Delivery vs Continuous Deployment
- **Continuous Integration (CI):** Automatically validates every push and pull request on GitHub-hosted `ubuntu-latest` (Python 3.12) via `.github/workflows/python-ci.yml` and preserves `.github/workflows/cicd.yml` (SAS pipeline static validation).
- **Continuous Delivery (CD):** After CI passes, the workflow starts a **temporary** Streamlit server on the runner (`127.0.0.1:8501`), verifies `/_stcore/health` (HTTP `200 ok`) and all 6 pages via `AppTest`, packages a clean versioned release bundle (`rodentsense-ai-<version>.tar.gz`, `SHA256SUMS.txt`, `release_manifest.json`), and publishes an immutable **GitHub Release** when an approved version tag (`v*.*.*`) is pushed.
- **Not Permanent Cloud Hosting:** The temporary GitHub Actions runner process is strictly for automated verification and is terminated immediately after smoke checks complete. The full operational application (live SAS MAS scoring, local MLflow registry, ASTORE verification, and live telemetry) runs locally at `http://localhost:8501`.

### 8.2 Pipeline Stages (`.github/workflows/python-ci.yml`)
1. **Job 1 — `ci-and-quality-gates`:** Python 3.12 setup, `pip install --no-cache-dir -r requirements.txt`, `pip check`, Ruff linting, project structure validation, offline Pytest (`-m "not integration"`) with coverage & JSON reports, ASTORE check (where present), credential scan, and `python -m utils.quality_gates --ci --pytest-report ci_pytest_report.json`.
2. **Job 2 — `streamlit-smoke-test` (`needs: ci-and-quality-gates`):** Runs `python scripts/ci_smoke_test.py` to launch temporary Streamlit on `127.0.0.1:8501`, confirm `/_stcore/health` returns HTTP `200 ok`, verify `/` HTTP `200`, smoke-test all 6 pages, and stop the server cleanly.
3. **Job 3 — `package-release` (`needs: [ci-and-quality-gates, streamlit-smoke-test]`):** Runs `python scripts/package_release.py` to create a versioned `.tar.gz` archive, `SHA256SUMS.txt`, and `release_manifest.json`, strictly excluding `.env`, tokens, `sas_model/*.astore`, `data/zip_freq_mapping.csv`, `mlflow.db`, `Leave it at the default setting/`, and local prediction logs.
4. **Job 4 — `publish-release` (`needs: [ci-and-quality-gates, streamlit-smoke-test, package-release]`, `if: startsWith(github.ref, 'refs/tags/v')`):** Publishes a versioned **GitHub Release** with checksums and manifest using GitHub's built-in `GITHUB_TOKEN`. Any failure in Jobs 1–3 automatically blocks release publication.

### 8.3 Publishing an Approved Version Release & Version Recovery
- **Publish a new version release (after PR review & merge to `main`):**
  ```powershell
  git tag -a v1.0.0 -m "RodentSense AI v1.0.0"
  git push origin v1.0.0
  ```
- **Version Recovery / Rollback:** All prior GitHub Releases remain preserved with `SHA256SUMS.txt` and `release_manifest.json`. To recover a previous version locally, download the prior release tarball from GitHub Releases, verify its SHA-256 checksum, and check out the corresponding tag (`git checkout v<previous>`).

---

## 9. Remaining Limitations & Troubleshooting

- **SAS OAuth Token Expiry:** SAS CLI access tokens expire periodically (typically 1 hour). Refresh using `sas-viya.exe job requests list --limit 1` (built-in refresh token) or re-authenticate via `sas-viya.exe auth loginCode`, then reload `$env:SAS_ACCESS_TOKEN` into session memory.
- **MLflow Offline:** Pages 3 and 4 gracefully detect an offline MLflow server (`127.0.0.1:5001`) without hanging; start the MLflow server command above and click **Refresh Registry**.
- **GitHub Public API Rate Limits:** Unauthenticated requests share a `60 requests/hour` IP quota; Page 6 caches results for 60 seconds and displays the reset timestamp cleanly if exceeded.
- **Live Drift / Production Accuracy:** Intentionally withheld until sufficient live predictions (`>= 30`) and post-inspection ground-truth labels exist.
