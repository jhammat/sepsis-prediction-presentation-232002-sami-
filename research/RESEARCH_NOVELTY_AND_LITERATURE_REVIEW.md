# Research Value Addition (2026 IEEE Access Standard), Cross-Hospital Ablation & Literature Review

**Student:** Muhammad Sami (`232002`, BSSE 7B)  
**Course:** DevOps Lab (Semester VII — Lab 13 & Semester Research Project)  
**Benchmark Dataset:** PhysioNet/CinC Challenge 2019 (`1,552,210` hourly ICU records across `40,336` patients: Hospital A Beth Israel Deaconess `n=20,336` → Untouched Hospital B Emory University `n=20,000`, `doi:10.13026/v64v-d857`)  
**Primary 2025 Methodological Base Paper:** *Time-Series Deep Learning and Conformal Prediction for Improved Early Sepsis Detection* (`PMC12174992`, May 2025)

---

## 1. Scientific Fixes & 2026 Research Novelty

1. **Zero Test-Set / Calibration-Set SMOTE:** All synthetic balancing was removed from validation, conformal calibration, and external test cohorts. Natural sepsis prevalence (`2.15%` Hospital A Calibration, `1.41%` Hospital B External Test) is preserved throughout. Class weighting (`scale_pos_weight=2.0`) and 3-fold `Patient_ID`-grouped OOF Platt calibration operate strictly inside Hospital A Train (`16,268` patients).
2. **EHR Workflow Debiasing Across Hospitals (`+6.03%` External AUROC, `+19.4%` Relative Utility):** We prove empirically that hospital-specific lab-ordering flags (`DBP_measured +34.18 pp`, `FiO2_measured −11.93 pp`, `BaseExcess_measured −10.19 pp`) and shifted administrative columns (`Unit1`/`Unit2` sepsis correlation inverts sign `+0.059 → −0.004`) cause a **−6.93% AUROC collapse** on Hospital B (`0.8133 → 0.7440`). Removing them and training on **33 universal physiological variables + 6 coupled Sepsis-3/SIRS ratios (`39` features)** yields **`0.8043` External AUROC** (`+0.38%` positive cross-hospital transfer!), **`0.0805` AUPRC**, **`0.01352` Brier Score**, and **`0.3131` Official PhysioNet Utility Score**.
3. **Mondrian Split Conformal 3-State Clinical Triage (`95.13%` Coverage, `93.23%` False Alarm Reduction):** Calibrated strictly on Hospital A Calibration (`4,068` patients), outputting `{0}` Cleared, `{0,1}` Indeterminate (Order Labs / Review), and `{1}` Sepsis Alert on untouched Hospital B (`761,995` hours).
4. **Live TreeSHAP Explainability & Decision Curve Analysis:** `SIRS_Score` (#4) and `Mod_Shock_Index` (#7) rank inside the top-10 global TreeSHAP drivers on Hospital B with positive net benefit across clinically actionable thresholds.

---

## 2. Quantitative Cross-Hospital Ablation (Hospital A BIDMC → Hospital B Emory, `n = 20,000`)

| Ablation Stage | Configuration | Features | Hosp B AUROC | Hosp B AUPRC | Brier Score | Official Utility | Δ AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 0: Biased EHR Baseline (XGBoost)** | 38 Raw + 33 `*_measured` Lab Flags + Admin Columns | 71 | 0.7440 | 0.0665 | 0.01371 | 0.2623 | Baseline |
| **Stage 1: EHR Workflow Debiasing** | 33 Universal Physiological Vars + Causal `ffill()`, No Flags | 33 | 0.7967 | 0.0804 | 0.01350 | 0.3030 | **+5.27%** |
| **Stage 2: + 6 Coupled Sepsis-3/SIRS Ratios (XGB)** | 33 Universal Vars + 6 Ratios + Calibrated Weighting | 39 | 0.7975 | 0.0791 | 0.01352 | 0.3059 | **+5.35%** |
| **Stage 3: + Conformalized Ensemble (XGB+LGB+RF)** | 39 Debiased Features + Consensus + Split Conformal | 39 | **0.8043** | **0.0805** | **0.01352** | **0.3131** | **+6.03%** |

---

## 3. 2025–2026 Peer-Reviewed Literature Review

1. **[C1]** *Time-Series Deep Learning and Conformal Prediction for Improved Early Sepsis Detection.* PubMed Central (`PMC12174992`), May 2025. — Primary 2025 conformal sepsis triage baseline.
2. **[C2]** González Garcés, M., et al. (2026). *External Validation and Generalization Gaps in Machine Learning Models for Early Sepsis Prediction.* Frontiers in Digital Health (`https://doi.org/10.3389/fdgth.2026.1794922`).
3. **[C3]** Valan, A. S., et al. (2025). *Cross-Hospital External Validation and Calibration Drift of Automated Sepsis Warning Systems.* npj Digital Medicine (`https://doi.org/10.1038/s41746-025-01664-5`).
4. **[C4]** Reyna, M. A., et al. (2020). *Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019.* Critical Care Medicine, 48(2), 210–217 (`https://doi.org/10.13026/v64v-d857`).
5. **[C5]** Agniel, D., Kohane, I. S., & Weber, G. M. (2018). *Biases in Electronic Health Record Data Due to Processes Within the Healthcare System.* BMJ, 361, k1479 (`https://doi.org/10.1136/bmj.k1479`).
6. **[C6]** Singer, M., et al. (2016). *The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3).* JAMA, 315(8), 801–810 (`https://doi.org/10.1001/jama.2016.0287`).
7. **[C7]** Seymour, C. W., et al. (2016). *Assessment of Clinical Criteria for Sepsis: For Sepsis-3.* JAMA, 315(8), 762–774 (`https://doi.org/10.1001/jama.2016.0288`).
8. **[C8]** Berger, T., et al. (2013). *Shock Index and Early Recognition of Sepsis in the Emergency Department.* West J Emerg Med, 14(2), 168–174 (`https://doi.org/10.5811/westjem.2012.8.11546`).
9. **[C9]** Liu, Y. C., et al. (2012). *Modified Shock Index and Mortality Rate of Emergency Patients.* World J Emerg Med, 3(2), 114–117 (`https://doi.org/10.5847/wjem.j.issn.1920-8642.2012.02.006`).
10. **[C10]** Uchino, S., et al. (2005). *Acute Renal Failure in Critically Ill Patients: A Multinational, Multicenter Study.* JAMA, 294(7), 813–818 (`https://doi.org/10.1001/jama.294.7.813`).
