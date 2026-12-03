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

# Load short-lived access token into current PowerShell session memory only
$creds = Get-Content "$env:USERPROFILE\.sas\credentials.json" -Raw | ConvertFrom-Json
$env:SAS_ACCESS_TOKEN = $creds.Default.'access-token'
$env:RUN_SAS_INTEGRATION_TESTS = "1"
Remove-Variable creds
```

Optional read-only GitHub Actions visibility for private repo `riyawankhede/RodentSense-AI`:
- Set `GITHUB_TOKEN` (fine-grained PAT with `Metadata: Read` and `Actions: Read` only) in `.env` or `.streamlit/secrets.toml`. Never commit `.env` or secrets.

### 7.3 Start Existing Local MLflow Server
```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001 --workers 1
```

### 7.4 Run Automated Tests, Reports & Quality Gates
```powershell
# Offline unit tests (same scope as GitHub Actions CI)
python -m pytest tests/ -v -m "not integration"

# Full local suite (including live authenticated SAS MAS integration tests) + JSON report
python -m pytest tests/ -v --json-report --json-report-file=data/latest_pytest_report.json

# Run MLOps quality gates (structure, ASTORE SHA-256, secret scan, thresholds, test report)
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

## 8. CI/CD Architecture & Deployment Status

- **Continuous Integration (Implemented — No Docker):**
  - `.github/workflows/python-ci.yml` executes Python 3.12 setup, dependency install (`--no-cache-dir`), `pip check`, `ruff` linting, project structure validation, offline Pytest unit tests with coverage & JSON report artifacts, credential leakage scan, and `python -m utils.quality_gates --ci --pytest-report ci_pytest_report.json`.
  - `.github/workflows/cicd.yml` (existing SAS static validation workflow) is preserved untouched.
- **Continuous Deployment (Explicitly Pending):**
  - GitHub-hosted runners cannot access local MLflow (`127.0.0.1:5001`) or local SAS CLI OAuth sessions. Deployment remains strictly gated (`SKIPPED / PENDING`) until an authorized non-Docker target (such as a branch-restricted Windows self-hosted runner or remote managed host with secrets) is approved.

---

## 9. Remaining Limitations & Troubleshooting

- **SAS OAuth Token Expiry:** SAS CLI tokens expire periodically; re-run `sas-viya.exe auth loginCode` and reload `$env:SAS_ACCESS_TOKEN` when HTTP `401` occurs. Automatic token renewal is intentionally not implemented without user authorization.
- **MLflow Offline:** Pages 3 and 4 gracefully detect an offline MLflow server (`127.0.0.1:5001`) without hanging; start the MLflow server command above and click **Refresh Registry**.
- **GitHub API HTTP 404:** Expected on private repositories until a read-only `GITHUB_TOKEN` is configured in `.env` or `.streamlit/secrets.toml`.
- **Live Drift / Production Accuracy:** Intentionally withheld until sufficient live predictions (`>= 30`) and post-inspection ground-truth labels exist.
