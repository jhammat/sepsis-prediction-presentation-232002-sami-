# SepsisLab 2026 — End-to-End DevOps & Conformal Early Sepsis Triage Capstone

**Author:** Muhammad Sami (`232002`) · **Class:** BSSE 7B · **Institution:** Air University, Islamabad  
**Research Topic:** Conformalized Domain-Debiased Early Sepsis Triage Across Hospitals (Hospital A BIDMC → Untouched Hospital B Emory, PhysioNet/CinC 2019, `40,336` ICU patients / `1,552,210` patient-hours)

---

## Architecture Overview (Multi-Tech Full-Stack + DevOps Pipeline)

```
Next.js 15 UI (:3000)  ──CORS/JSON──▶  PHP 8.3 REST API (:8000)  ──HTTP──▶  Python 3.11 ML Engine (:5000)
                                              │                                       │
                                      data/hospital_b_emory_sample.csv       sepsis_prediction_model.pkl
                                      (Validation + Sepsis-3 Audit)          (Debiased Ensemble + Conformal + TreeSHAP)
```

---

## Clean Folder Structure (Easy Navigation)

| Folder / File | Purpose |
| :--- | :--- |
| [`frontend/`](frontend/) | **Next.js 15 (React + TypeScript)** clinical dashboard with modular components (`Header.tsx`, `HeroSection.tsx`, `TriageCalculator.tsx`, `ResearchBenchmarks.tsx`, `CohortTester.tsx`, `LiteratureSection.tsx`) and multi-stage `Dockerfile`. |
| [`backend/`](backend/) | **Mandatory PHP 8.3 REST API** (`public/index.php`, `src/ClinicalHelper.php`, `tests/api_test.php`) handling CORS, clinical validation, Hospital B dataset API, and ML proxying + multi-stage `Dockerfile`. |
| [`ml-service/`](ml-service/) | **Python 3.11 Flask ML Engine** serving the verified 2026 debiased ensemble (`XGBoost + LightGBM + Random Forest`), Mondrian Split Conformal triage, live `TreeSHAP`, and 8-test audit suite + multi-stage `Dockerfile`. |
| [`data/`](data/) | Real Hospital B sample cohort (`hospital_b_emory_sample.csv`) and all verified 2026 ablation, workflow-shift, and conformal triage CSVs. |
| [`research/`](research/) | Full training script (`train_2026_research_pipeline.py`), notebook, literature review, and 300-DPI IEEE figures. |
| [`.github/workflows/`](.github/workflows/) | Decoupled CI/CD: `backend-ci.yml`, `frontend-ci.yml`, and full-stack `integration-e2e.yml` quality gate. |
| [`ansible/`](ansible/) | Container `inventory.ini` and idempotent `install_monitoring.yml` playbook (`community.docker.docker`). |
| [`paper/`](paper/) | Overleaf-ready IEEEtran LaTeX manuscript (`main.tex`, `references.bib`, `figures/`, and compiled PDF). |
| [`compose.yaml`](compose.yaml) | Single-command multi-container orchestration (`docker compose up --build -d`). |

---

## Key 2026 Research Results (Zero Test-Set SMOTE · Zero Patient Overlap)

- **Cross-Hospital Generalization (Hospital A BIDMC → Untouched Hospital B Emory, `n=20,000`):**
  - Biased Baseline XGBoost (71 features with `*_measured` lab flags): **0.7440 AUROC** (`−6.93%` collapse), **0.2623 Utility**
  - **Debiased 2026 Consensus Ensemble (39 universal features + 6 Sepsis-3/SIRS ratios):** **0.8043 AUROC** (**`+6.03%`** gain, positive `+0.38%` A→B transfer), **0.0805 AUPRC**, **0.01352 Brier**, **0.3131 Official PhysioNet Utility** (**`+19.4%`** relative)
- **Mondrian Split Conformal 3-State Triage on Hospital B (`761,995` hours):**
  - At $\alpha = 0.05$: **95.13% empirical coverage** (`Y=1: 95.46%`, `Y=0: 95.12%`) and **93.23% hard false-alarm reduction** by abstaining on uncertain cases (`Indeterminate {0,1} — Order Labs`).
  - At $\alpha = 0.10$: **92.19% empirical coverage** and **85.08% hard false-alarm reduction**.

---

## Quick Start

### 1. Run Entire Stack with Docker Compose (Single Command)
```bash
cp .env.example .env
docker compose up --build -d
docker compose ps
```
- **Next.js Clinical UI:** `http://localhost:3000` (or `http://<EC2_PUBLIC_IP>:3000`)
- **PHP 8.3 REST API:** `http://localhost:8000/api/health`
- **Python ML Engine:** `http://localhost:5000/api/health`

### 2. Run Ansible Idempotent Container Configuration
```bash
ansible-playbook -i ansible/inventory.ini ansible/install_monitoring.yml
# Run a second time to verify idempotency (changed=0)
ansible-playbook -i ansible/inventory.ini ansible/install_monitoring.yml
```

### 3. Run Local Automated Tests
```bash
# Python ML & Scientific Audit Suite (8 tests)
cd ml-service && python -m unittest discover -s tests -v

# PHP 8.3 REST API Syntax & Unit Tests
php -l backend/public/index.php && php backend/tests/api_test.php

# Next.js TypeScript & Production Build Check
cd frontend && npm run typecheck && npm run build
```
