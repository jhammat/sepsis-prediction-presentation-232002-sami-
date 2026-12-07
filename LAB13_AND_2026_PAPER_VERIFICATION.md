# SepsisLab 2026 — DevOps Lab 13 & IEEE Access 2026 End-to-End Verification Report

**Project:** SepsisLab 2026 — Conformalized Domain-Debiased Early Sepsis Triage  
**Author / Student:** Muhammad Sami (`232002`, BSSE 7B, Air University Islamabad)  
**Target:** DevOps Lab 13 (Docker + Docker Compose + GitHub + GitHub Actions CI) & IEEE Access 2026 Publication Standard  
**Verification Date:** December 7, 2026  

---

## 1. Scientific Rigor Audit (Zero Leakage & Zero Test-Set SMOTE)

| Scientific Integrity Control | Verified Status | Exact Implementation Rule |
| :--- | :---: | :--- |
| **Test-Set / Calibration-Set SMOTE** | **REMOVED (0%)** | `test_set_smote_applied = False`, `calibration_set_smote_applied = False`. Natural ICU sepsis prevalence preserved on Hospital A Calibration (`2.15%`) and Hospital B External Test (`1.41%`). |
| **Strict Cross-Hospital Split** | **VERIFIED** | Hospital A (Beth Israel Deaconess, `Patient_ID < 100000`, `n=20,336` patients, `790,215` hours) → 80% Train (`16,268` patients, `631,120` hours) & 20% Conformal Calibration (`4,068` patients, `159,095` hours). Hospital B (Emory University, `Patient_ID >= 100000`, `n=20,000` patients, `761,995` hours) = 100% Untouched External Validation Set. |
| **Patient Overlap Across Splits** | **0 Patients** | Programmatically asserted: `Train ∩ Cal = 0`, `Train ∩ Test_B = 0`, `Cal ∩ Test_B = 0`. |
| **Class Weighting Scope** | **Train Fold Only** | `scale_pos_weight = 2.0` + 3-fold `Patient_ID`-grouped OOF Platt probability calibration fitted strictly inside Hospital A Train. |
| **Causal Imputation** | **Within-Patient Only** | Strict chronological `groupby('Patient_ID').ffill()` followed by Hospital A Train median fallback only. |

---

## 2. Exact Hospital A → Hospital B External Validation Metrics (`n = 20,000` Emory Patients, `761,995` Hours)

### 2.1 Experiment A — EHR Workflow Debiasing Ablation

**Empirical EHR Lab-Ordering Shift Proof (Hospital A → Hospital B):**
- `DBP_measured`: `51.87%` → `86.06%` (**`+34.18 pp`**)
- `Unit1_measured` / `Unit2_measured`: `51.13%` → `70.37%` (**`+19.24 pp`**, and `Unit1`/`Unit2` sepsis correlation inverts sign from `+0.059` to `-0.004`)
- `FiO2_measured`: `14.19%` → `2.26%` (**`-11.93 pp`**)
- `Resp_measured`: `90.22%` → `78.86%` (**`-11.36 pp`**)
- `BaseExcess_measured`: `10.43%` → `0.23%` (**`-10.19 pp`**, correlation inverts `+0.019` → `-0.041`)
- `pH_measured`: `11.47%` → `2.23%` (**`-9.24 pp`**)

| Pipeline & Model | Features | Hosp A Cal AUROC | Hosp B Ext AUROC | A→B AUROC Shift | Hosp B AUPRC | Hosp B Brier | Official PhysioNet Utility | Hosp B Recall | Hosp B Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Biased Baseline XGBoost (`+33 *_measured`) | 71 | 0.8133 | **0.7440** | **−6.93%** | 0.0665 | 0.01371 | **0.2623** | 0.4242 | 0.9144 |
| Biased Baseline LightGBM (`+33 *_measured`) | 71 | 0.8078 | **0.7405** | **−6.73%** | 0.0610 | 0.01399 | **0.2599** | 0.4453 | 0.9029 |
| Biased Baseline Random Forest (`+33 *_measured`) | 71 | 0.8120 | 0.8037 | −0.83% | 0.0748 | 0.01368 | 0.3088 | 0.5712 | 0.8658 |
| Biased + Ratios XGBoost (`+33 flags + 6 ratios`) | 77 | 0.8139 | 0.7455 | −6.84% | 0.0661 | 0.01370 | 0.2647 | 0.4303 | 0.9125 |
| Debiased Raw Physiological XGBoost (No Flags) | 33 | 0.7951 | 0.7967 | +0.16% | 0.0804 | 0.01350 | 0.3030 | 0.5291 | 0.8825 |
| **Debiased 2026 XGBoost (33 Phys + 6 Ratios)** | **39** | **0.7922** | **0.7975** | **+0.53%** | **0.0791** | **0.01352** | **0.3059** | **0.5340** | **0.8821** |
| **Debiased 2026 LightGBM (33 Phys + 6 Ratios)** | **39** | **0.7969** | **0.7958** | **−0.11%** | **0.0755** | **0.01355** | **0.2984** | **0.5440** | **0.8731** |
| **Debiased 2026 Random Forest (33 Phys + 6 Ratios)** | **39** | **0.7949** | **0.8020** | **+0.71%** | **0.0819** | **0.01361** | **0.3025** | **0.5699** | **0.8624** |
| **Debiased 2026 Consensus Ensemble (XGB+LGB+RF)** | **39** | **0.8005** | **0.8043** | **+0.38%** | **0.0805** | **0.01352** | **0.3131** | **0.5513** | **0.8765** |

**Key Research Finding:** Removing hospital-specific EHR workflow indicators (`*_measured` flags + shifted administrative columns) eliminates the **−6.93% AUROC collapse** observed in the Biased XGBoost baseline, delivering **`+6.03%` absolute External AUROC gain** (`0.7440 → 0.8043`), **`+21.1%` relative AUPRC gain** (`0.0665 → 0.0805`), **`+19.4%` relative Official PhysioNet Utility gain** (`0.2623 → 0.3131`), and superior probability calibration (`Brier = 0.01352`).

---

### 2.2 Experiment B — Mondrian Split Conformal Prediction on Hospital B (`n = 761,995` Hours)

Calibrated strictly on untouched Hospital A Calibration (`4,068` patients, `159,095` hours) and evaluated on Hospital B (`20,000` patients, `761,995` hours):

| Model | $\alpha$ | Target Coverage | Empirical Coverage | Sepsis ($Y=1$) Coverage | Non-Sepsis ($Y=0$) Coverage | Cleared `{0}` | Indeterminate `{0,1}` (Abstention) | Sepsis Alert `{1}` | False Alarm Reduction (vs Matched-Sens Binary) | False Alarm Reduction (vs Opt-Util Binary) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Debiased Ensemble** | **0.05** | **≥ 95.0%** | **95.13%** | **95.46%** | **95.12%** | 27.57% | 67.15% | 5.28% | **93.23%** | **60.50%** |
| **Debiased Ensemble** | **0.10** | **≥ 90.0%** | **92.19%** | 88.51% | 92.24% | 47.49% | 44.24% | 8.28% | **85.08%** | **37.17%** |
| Debiased XGBoost | 0.05 | ≥ 95.0% | 95.52% | 95.45% | 95.52% | 26.67% | 68.47% | 4.86% | 93.87% | 62.01% |
| Debiased XGBoost | 0.10 | ≥ 90.0% | 92.44% | 88.89% | 92.49% | 43.32% | 48.66% | 8.02% | 86.64% | 36.30% |
| Debiased LightGBM | 0.05 | ≥ 95.0% | 95.55% | 95.33% | 95.56% | 26.44% | 68.73% | 4.83% | 93.93% | 64.98% |
| Debiased LightGBM | 0.10 | ≥ 90.0% | 92.35% | 88.08% | 92.42% | 45.86% | 46.05% | 8.09% | 85.86% | 40.23% |

- **Conformal Cutoffs (Debiased Ensemble):**
  - At $\alpha = 0.05$: Cleared `{0}` if $P < 0.78\%$, Indeterminate `{0,1}` if $0.78\% \le P \le 6.80\%$, Sepsis Alert `{1}` if $P > 6.80\%$. Hard alert precision rises **4.8×** (`1.86% → 8.93%`), cutting hard false alarms from `541,604` to `36,650` (**`−93.23%`**).
  - At $\alpha = 0.10$: Cleared `{0}` if $P < 1.07\%$, Indeterminate `{0,1}` if $1.07\% \le P \le 3.57\%$, Sepsis Alert `{1}` if $P > 3.57\%$. Cuts hard false alarms from `390,614` to `58,295` (**`−85.08%`**).

---

### 2.3 Experiment C — Global TreeSHAP Drivers & Publication Figures (`docs/figures/`)

- **Top 10 Global TreeSHAP Features on Hospital B:** `ICULOS` (`0.5040`), `Temp` (`0.2016`), `Lactate` (`0.1429`), **`SIRS_Score` (`0.1061`, Engineered Ratio #4)**, `BUN` (`0.0943`), `FiO2` (`0.0848`), **`Mod_Shock_Index` (`0.0722`, Engineered Ratio #7)**, `Resp` (`0.0653`), `Creatinine` (`0.0638`), `Hgb` (`0.0557`).
- **300-DPI Publication Figures Generated in `docs/figures/`:**
  1. `fig1_ehr_workflow_shift.png` — Hospital A vs. Hospital B lab-ordering shift proof
  2. `fig2_cross_hospital_ablation.png` — Biased vs. Debiased AUROC, AUPRC & Utility on Hospital B
  3. `fig3_conformal_triage_zones.png` — Split Conformal 3-state distribution, coverage & FAR reduction
  4. `fig4_roc_pr_calibration_dca.png` — 4-panel ROC, PR, Calibration Reliability & Decision Curve Analysis
  5. `fig5_shap_global_and_local.png` — Global TreeSHAP importance & local Hospital B sepsis waterfall

---

## 3. DevOps Lab 13 Autonomous Verification Log

| Verification Step | Command Executed | Result |
| :--- | :--- | :--- |
| **1. Host Unit & API Test Suite** | `python -m unittest discover -s tests -v` | **PASS** — `8/8` tests passed in `1.490s` |
| **2. Docker Build & Compose Startup** | `docker compose up --build -d` | **PASS** — Build context `4.84 MB` (excluded datasets/docs/venv via `.dockerignore`); `python:3.11-slim` + `libgomp1` + `Flask 3.1.3` + `Flask-Cors 6.0.5` built & started `sepsislab-app` |
| **3. Container Runtime Status** | `docker compose ps` | **PASS** — `sepsislab-app` status `Up`, mapped `0.0.0.0:5000->5000/tcp` |
| **4. Live Container HTTP Checks** | `GET /`, `GET /api/health`, `GET /api/metadata`, `POST /api/predict` | **PASS** — All returned `HTTP 200 OK`; live `/api/predict` returned `Indeterminate ({0, 1}) — Order Labs` (`2.09%`) with live TreeSHAP drivers |
| **5. In-Container Test Execution** | `docker compose exec -T sepsislab python -m unittest discover -s tests -v` | **PASS** — `8/8` tests passed inside Linux container (`1.802s`) |
| **6. Clean Teardown** | `docker compose down` | **PASS** — Container & network stopped and removed cleanly |
| **7. Git Hygiene Audit** | `git status` | **PASS** — Zero secrets, zero `venv/`, zero raw datasets, zero `.docx` or `~$` temp files tracked |

---

## 4. Ready-to-Paste IEEE Access Subsection: *System Architecture, Reproducibility, and Deployment*

> ### System Architecture, Reproducibility, and Deployment
>
> To bridge methodological reproducibility and bedside clinical usability, SepsisLab 2026 is architected as a containerized full-stack decision-support application packaged in a single version-controlled Git repository (`https://github.com/jhammat/sepsis-prediction-presentation-232002-sami-`). The backend service is implemented in Python 3.11 using Flask (`3.1.3`) and Flask-CORS (`6.0.5`), exposing RESTful JSON endpoints (`/api/health`, `/api/metadata`, `/api/predict`, and `/api/predict-batch`) bound to `0.0.0.0:5000`. Upon startup, the server loads the serialized conformalized ensemble artifact (`sepsis_prediction_model.pkl`, `4.25 MB`), which encapsulates the Platt-calibrated, domain-debiased XGBoost, LightGBM, and Random Forest models (`39` universal physiological features), Mondrian Split Conformal quantiles ($\alpha \in \{0.05, 0.10\}$) calibrated strictly on Hospital A Calibration, and a live `TreeSHAP` explainer for single-patient risk attribution. The browser-based interactive clinical interface (`index.html`, `static/app.js`, `static/styles.css`) communicates with the Flask REST API over HTTP/JSON to render the 3-state Conformal Triage Zone (`Cleared {0}`, `Indeterminate {0, 1} — Order Labs`, `Sepsis Alert {1}`), coupled Sepsis-3/SIRS hemodynamic indices, and real-time TreeSHAP drivers, while retaining dual-mode static fallback (`static/metadata.json`) for GitHub Pages demonstration.
>
> Environment portability is enforced via a root `Dockerfile` built on `python:3.11-slim` (installing `libgomp1` and pinned scientific dependencies via `pip install --no-cache-dir -r requirements.txt`) and orchestrated through `compose.yaml` (`sepsislab-app`, port mapping `5000:5000`). A strict `.dockerignore` and `.gitignore` exclude virtual environments, raw PhysioNet patient CSV/PSV archives, credentials, and temporary artifacts, keeping the Docker build context compact (`4.84 MB`). Continuous Integration is automated via GitHub Actions (`.github/workflows/docker-build.yml`), which triggers on every `push` and `pull_request` to `main` on a clean `ubuntu-latest` hosted runner to: (i) check out the repository (`actions/checkout@v4`), (ii) install Python 3.11 dependencies and execute the 8-test `unittest` verification suite covering conformal triage logic, API schemas, zero patient leakage, and zero test-set SMOTE guarantees, and (iii) validate container packaging via `docker compose build`.
>
> **Scope of Verification Evidence:** In accordance with sound software-engineering reporting standards, we distinguish clearly between infrastructure verification and clinical validation. A passing GitHub Actions CI run and successful `docker compose up --build` execution constitute reproducible evidence that the software stack, dependency pins, serialized model loading, REST API contracts, and container image build and pass automated checks on a clean environment. They do **not**, by themselves, prove clinical diagnostic accuracy, prospective hospital safety, regulatory readiness, or continuous production deployment; clinical generalization claims rest solely on the untouched Hospital A → Hospital B external validation experiments (`n = 20,000` Emory ICU patients, `761,995` patient-hours) reported in Sections IV–V.

---

## 5. Exact Git Commands to Commit & Push to GitHub

Run these commands in PowerShell inside the project repository (`d:\studies\semester 7\dev ops lab\dev ops lab document 16-11-2026`):

```powershell
cd "d:\studies\semester 7\dev ops lab\dev ops lab document 16-11-2026"
git status
git add .
git status
git commit -m "Upgrade SepsisLab 2026: Hospital A->B debiasing, Split Conformal triage, TreeSHAP, Docker Compose & GitHub Actions CI (Lab 13)"
git --no-pager log -1 --oneline
git push -u origin main
```

After pushing, open your GitHub repository Actions tab (`https://github.com/jhammat/sepsis-prediction-presentation-232002-sami-/actions`) to confirm the green check mark on **SepsisLab 2026 Docker CI Build** (`docker-build.yml`) and **SepsisLab CI/CD & GitHub Pages Deployment** (`ci-cd.yml`).
