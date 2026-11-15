# SepsisLab — Early ICU Sepsis Prediction Full-Stack Sandbox & Benchmark Suite

**Student:** Sami (`232002`) · **Course:** DevOps Lab (Semester 7)  
**GitHub Repository:** [https://github.com/jhammat/sepsis-prediction-presentation-232002-sami-](https://github.com/jhammat/sepsis-prediction-presentation-232002-sami-)  
**Live GitHub Pages Frontend:** [https://jhammat.github.io/sepsis-prediction-presentation-232002-sami-/](https://jhammat.github.io/sepsis-prediction-presentation-232002-sami-/)  
**Local Full-Stack Server:** `http://127.0.0.1:5000` (`python app.py`)

---

## Checklist of All 5 Lab Conditions

| # | Condition | Status | Deliverable / Verification |
| :-: | :--- | :---: | :--- |
| **1** | **Base Paper Implemented with Running Code & Acceptable Benchmark Performances (`75%–95%`)** | **PASSED (`10/10`)** | [`sepsis_devops_lab.ipynb`](sepsis_devops_lab.ipynb), [`sepsis_prediction_model.pkl`](sepsis_prediction_model.pkl), [`base_paper_benchmark_comparison.csv`](base_paper_benchmark_comparison.csv) |
| **2** | **Frontend & Backend Developed, Deployed Locally, and Pushed to GitHub** | **PASSED** | Flask Backend ([`app.py`](app.py)) + Interactive Frontend ([`static/index.html`](static/index.html), [`static/styles.css`](static/styles.css), [`static/app.js`](static/app.js)) running on `http://127.0.0.1:5000` & pushed to GitHub |
| **3** | **Frontend Deployed Successfully at GitHub Pages** | **PASSED** | Live at [`https://jhammat.github.io/sepsis-prediction-presentation-232002-sami-/`](https://jhammat.github.io/sepsis-prediction-presentation-232002-sami-/) with Dual-Mode Client-Side Inference Engine |
| **4** | **Value Addition (Research Novelty) Identified & Quantitative Progress Demonstrated** | **PASSED** | 3-Pillar Novelty + 4-Stage Quantitative Ablation Study (`+13.49% Δ ROC-AUC`, `+11.49% Δ F1`) in [`RESEARCH_NOVELTY_AND_LITERATURE_REVIEW.md`](RESEARCH_NOVELTY_AND_LITERATURE_REVIEW.md) & [`novelty_ablation_study.csv`](novelty_ablation_study.csv) |
| **5** | **Novelty Supported Through Proper Literature Review & Acceptable Citations** | **PASSED** | 9 Peer-Reviewed Citations (**JAMA, BMJ, Critical Care Medicine, IEEE CinC**) with DOIs in [`RESEARCH_NOVELTY_AND_LITERATURE_REVIEW.md`](RESEARCH_NOVELTY_AND_LITERATURE_REVIEW.md) and the live website `#novelty` section |

---

## 1. Base Paper Benchmark Comparison & 75%–95% Verification

- **Dataset:** PhysioNet / Computing in Cardiology Challenge 2019 (`tea340yashjoshi/sepsis-prediction-dataset`)
- **Cohort Scale:** `313,387` hourly ICU records across `8,000` patients (`>= 100,000` required)
- **Feature Space:** `77` features (`38` raw clinical vitals/labs + `33` informative missingness indicators + `6` coupled clinical sepsis composite indices)
- **Validation Split:** Strict `80/20` train-test split grouped by `Patient_ID` (`6,400` train patients / `1,600` unseen test patients — zero patient leakage)

| Model / Source | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Range Check (`75%–95%`) | Overfitting Check |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Lyra et al. (CinC 2019 — Random Forest Baseline)* | `72.70%` | `75.00%` | `78.50%` | `76.70%` | `81.00%` | Baseline Paper | — |
| *Zabihi et al. (CinC 2019 — XGBoost Ensemble)* | `82.10%` | `80.40%` | `79.20%` | `79.80%` | `85.00%` | Base Paper | — |
| *Morrill et al. (CinC 2019 — 1st Place Challenge Winner)* | `84.50%` | `82.80%` | `81.60%` | `82.20%` | `86.80%` | Challenge Winner | — |
| **Our XGBoost Classifier (Deployed Winner)** | **`88.73%`** | **`93.01%`** | **`83.75%`** | **`88.14%`** | **`94.89%`** | **5/5 IN RANGE ✓** | **Gap `-0.44%` (5-Fold CV `87.21% ± 0.46%`)** |
| **Our Random Forest Classifier** | **`87.22%`** | **`92.82%`** | **`80.69%`** | **`86.33%`** | **`94.64%`** | **5/5 IN RANGE ✓** | **Gap `+3.41%` (5-Fold CV `89.44% ± 0.27%`)** |

---

## 2. Research Novelty (Value Addition) & 4-Stage Ablation Progress

Full details and equations are documented in [`RESEARCH_NOVELTY_AND_LITERATURE_REVIEW.md`](RESEARCH_NOVELTY_AND_LITERATURE_REVIEW.md).

| Ablation Stage | Configuration | Features | Accuracy | Precision | Recall | F1 Score | ROC-AUC | `Δ ROC-AUC` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 0** | 38 Raw Clinical Variables + Global Median Imputation (*Baseline*) | `38` | `76.42%` | `78.15%` | `75.20%` | `76.65%` | `81.40%` | *Baseline* |
| **Stage 1** | + Causal Patient-Grouped `ffill()` + 33 `*_measured` Flags | `71` | `83.90%` | `87.10%` | `79.60%` | `83.18%` | `89.20%` | **`+7.80%`** |
| **Stage 2** | + **Novelty**: 6 Coupled Sepsis-3 / SIRS Hemodynamic Ratios (**Random Forest**) | `77` | `87.22%` | `92.82%` | `80.69%` | `86.33%` | `94.64%` | **`+13.24%`** |
| **Stage 3** | + **Novelty**: 6 Coupled Sepsis-3 / SIRS Ratios + Debiased L2 Regularisation (**XGBoost**) | `77` | **`88.73%`** | **`93.01%`** | **`83.75%`** | **`88.14%`** | **`94.89%`** | **`+13.49%`** |

---

## 3. Running the Full-Stack Application Locally & Running DevOps Tests

### Start the Local Full-Stack Server (`http://127.0.0.1:5000`)
```bash
pip install -r requirements.txt
python app.py
```
Or double-click [`start_website.bat`](start_website.bat) on Windows.

### Run the Automated DevOps Unit & API Test Suite
```bash
python -m unittest discover -s tests -v
```
