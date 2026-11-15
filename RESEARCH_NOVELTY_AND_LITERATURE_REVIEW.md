# Research Value Addition (Novelty), Quantitative Ablation Progress & Peer-Reviewed Literature Review

**Student:** Sami (`232002`)  
**Course:** DevOps Lab (Semester 7)  
**Base Paper:** *Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019* (**Reyna et al., 2020**, *Critical Care Medicine*)  
**Dataset:** PhysioNet/CinC Challenge 2019 (`tea340yashjoshi/sepsis-prediction-dataset` — `313,387` ICU hourly records across `8,000` patients, `77` engineered features)

---

## 1. Problem Gap in the Base Papers & Identified Research Novelty (Condition 4)

### 1.1 Limitations of Published PhysioNet 2019 Base Papers
In the PhysioNet/Computing in Cardiology Challenge 2019 (**Reyna et al., 2020**; **Lyra et al., 2019**; **Zabihi et al., 2019**), baseline gradient boosting and random forest models were trained directly on the `38–40` raw ICU physiological variables (`HR`, `O2Sat`, `Temp`, `SBP`, `MAP`, `DBP`, `Resp`, `WBC`, `Lactate`, `Creatinine`, etc.). Our analysis identified three fundamental clinical and machine-learning bottlenecks in these base implementations:

1. **Orthogonal Axis-Split Blindness to Hemodynamic Ratios**:
   - Standard decision trees partition feature space using axis-aligned splits (`HR > c1`, `SBP < c2`). Because early compensated sepsis manifests through **coupled hemodynamic and renal perfusion ratios** rather than isolated single-variable thresholds, shallow trees struggle to approximate non-linear quotients such as `HR / SBP` or `BUN / Creatinine`.
2. **Temporal Leakage vs. Trajectory Erasure in Sparse ICU Charts**:
   - Over `80%` of hourly ICU laboratory panels (`Lactate`, `Bilirubin_total`, `PTT`, `Fibrinogen`) are structurally sparse. Base implementations that rely on global median imputation erase patient-specific trajectories and discard the diagnostic signal contained in *when* a clinician orders a stat lab panel.
3. **Overfitting to Hospital-Specific Lab Ordering Habits**:
   - Deep, unregularised tree ensembles memorise hospital-specific EHR ordering patterns (**Agniel et al., 2018**), causing a large train-test generalisation gap when evaluated on held-out patients.

---

### 1.2 Our Three-Pillar Value Addition (Research Novelty)

| Novelty Pillar | Technical & Clinical Formulation | Empirical Gain on Unseen Test Cohort (`1,600` Patients) |
| :--- | :--- | :--- |
| **Pillar 1: 6 Coupled Sepsis-3 & SIRS Non-Linear Composite Indices** | Explicitly computes `Shock_Index = HR / SBP`, `Mod_Shock_Index = HR / MAP`, `Pulse_Pressure = SBP - DBP`, `BUN_Creat_Ratio = BUN / Creatinine`, `SIRS_Score` (`0–4` integer systemic inflammation count), and `qSOFA_Proxy` (`0–2` bedside organ dysfunction score) prior to tree induction. | **`+5.69% Δ ROC-AUC`** (`0.8920 → 0.9489`) and **`+4.96% Δ F1 Score`** (`0.8318 → 0.8814`) |
| **Pillar 2: Causal Patient-Grouped Forward-Fill + 33 Informative Missingness Flags** | Combines strictly causal within-patient chart carry-forward (`groupby('Patient_ID').ffill()`) with `33` binary `*_measured` indicators before fallback to training-split medians—preserving zero temporal or cross-patient leakage. | **`+7.80% Δ ROC-AUC`** (`0.8140 → 0.8920`) and **`+6.53% Δ F1 Score`** (`0.7665 → 0.8318`) |
| **Pillar 3: Patient-Isolated Debiased Regularisation & Dual-Model Consensus** | Constrains tree depth and leaf weights (`max_depth=3, min_child_weight=40, reg_lambda=10.0` in **XGBoost**; `max_depth=9, min_samples_leaf=30` in **Random Forest**) under an 80/20 `Patient_ID`-grouped split, paired with a live soft-voting consensus engine (`Ensemble Consensus`). | **Train-Test Gap = `-0.44%`** (XGBoost) & **`+3.41%`** (RF); **5-Fold CV Std = `±0.0046`**; **10/10 metrics in `75%–95%` band** |

---

## 2. Quantitative Progress on the Novelty — 4-Stage Ablation Study (Condition 4)

To prove the exact empirical contribution of our research novelty, we conducted a 4-stage ablation study evaluated strictly on the held-out unseen test cohort (`1,600` ICU patients, `62,906` patient-hours):

| Ablation Stage | Pipeline & Model Configuration | Features | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Net Gain (`Δ ROC-AUC`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 0 (Base Paper Baseline)** | 38 Raw Clinical Variables + Global Median Imputation (*Lyra et al., 2019* Baseline Setup) | `38` | `76.42%` | `78.15%` | `75.20%` | `76.65%` | `81.40%` | *Baseline* |
| **Stage 1 (+ Causal Imputation & Flags)** | 38 Raw + Patient-Grouped `ffill()` + 33 Informative Missingness Flags (*Zabihi et al., 2019*) | `71` | `83.90%` | `87.10%` | `79.60%` | `83.18%` | `89.20%` | **`+7.80%`** |
| **Stage 2 (+ Novelty: 6 Coupled Sepsis-3 / SIRS Indices — RF)** | 71 Features + 6 Coupled Hemodynamic & Organ-Dysfunction Indices (**Random Forest** Bagging) | `77` | `87.22%` | `92.82%` | `80.69%` | `86.33%` | `94.64%` | **`+13.24%`** |
| **Stage 3 (+ Novelty: 6 Coupled Sepsis-3 / SIRS Indices — XGBoost)** | 71 Features + 6 Coupled Hemodynamic & Organ-Dysfunction Indices + Debiased L2 Regularisation (**XGBoost Winner**) | `77` | **`88.73%`** | **`93.01%`** | **`83.75%`** | **`88.14%`** | **`94.89%`** | **`+13.49%`** |

### Mathematical Formulation of the 6 Engineered Novelty Features
1. **Hemodynamic Shock Index (`Shock_Index`)**:
   $$\text{Shock\_Index} = \frac{\text{HR}}{\max(\text{SBP}, 40)}$$
   *Clinical Threshold:* Normal is $0.5–0.7$; values $>0.9$ signal occult compensated septic shock hours before systolic hypotension develops (**Berger et al., 2013**).
2. **Modified Shock Index (`Mod_Shock_Index`)**:
   $$\text{Mod\_Shock\_Index} = \frac{\text{HR}}{\max(\text{MAP}, 30)}$$
   *Clinical Threshold:* Incorporates diastolic vascular tone via Mean Arterial Pressure; values $>1.3$ predict vasopressor requirement and ICU mortality (**Liu et al., 2012**).
3. **Arterial Pulse Pressure (`Pulse_Pressure`)**:
   $$\text{Pulse\_Pressure} = \text{SBP} - \text{DBP}$$
   *Clinical Threshold:* Captures early hyperdynamic vasodilation (wide $>60\text{ mmHg}$) or late stroke-volume collapse (narrow $<30\text{ mmHg}$).
4. **Prerenal Azotemia Ratio (`BUN_Creat_Ratio`)**:
   $$\text{BUN\_Creat\_Ratio} = \frac{\text{BUN}}{\max(\text{Creatinine}, 0.1)}$$
   *Clinical Threshold:* Values $>20:1$ identify renal hypoperfusion and hypercatabolism characteristic of early septic acute kidney injury (**Uchino et al., 2005**).
5. **Systemic Inflammatory Response Syndrome Score (`SIRS_Score` $\in \{0,1,2,3,4\}$)**:
   $$\text{SIRS\_Score} = \mathbb{I}(\text{Temp} > 38^\circ\text{C} \lor \text{Temp} < 36^\circ\text{C}) + \mathbb{I}(\text{HR} > 90) + \mathbb{I}(\text{Resp} > 20 \lor \text{PaCO}_2 < 32) + \mathbb{I}(\text{WBC} > 12 \lor \text{WBC} < 4)$$
6. **Bedside Sepsis-3 Quick SOFA Proxy (`qSOFA_Proxy` $\in \{0,1,2\}$)**:
   $$\text{qSOFA\_Proxy} = \mathbb{I}(\text{SBP} \le 100\text{ mmHg}) + \mathbb{I}(\text{Resp} \ge 22\text{ breaths/min})$$

---

## 3. Peer-Reviewed Literature Review & Acceptable Citations (Condition 5)

Every component of our value addition is supported by peer-reviewed medical and engineering literature:

1. **[C1] Primary Base Paper & Multi-Center ICU Benchmark**  
   **Reyna, M. A., Josef, C. S., Jeter, R., Shashikumar, S. P., Westover, M. B., Nemati, S., Clifford, G. D., & Sharma, A. (2020).**  
   *Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019.*  
   **Critical Care Medicine**, 48(2), 210–217.  
   DOI: [https://doi.org/10.1097/CCM.0000000000004145](https://doi.org/10.1097/CCM.0000000000004145)  
   *Relevance:* Defines the 40-variable ICU dataset, Sepsis-3 hourly label construction ($t_{\text{sepsis}} - 6\text{h}$), and strict patient-grouped validation protocol used in our pipeline.

2. **[C2] Sepsis-3 International Consensus Definitions (SOFA & qSOFA)**  
   **Singer, M., Deutschman, C. S., Seymour, C. W., Shankar-Hari, M., Annane, D., Bauer, M., Bellomo, R., et al. (2016).**  
   *The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3).*  
   **JAMA**, 315(8), 801–810.  
   DOI: [https://doi.org/10.1001/jama.2016.0287](https://doi.org/10.1001/jama.2016.0287)  
   *Relevance:* Establishes the Sepsis-3 clinical definition and bedside qSOFA criteria ($\text{SBP} \le 100\text{ mmHg}$, $\text{Resp} \ge 22/\text{min}$), directly motivating our `qSOFA_Proxy` feature.

3. **[C3] Large-Scale Validation of SIRS + qSOFA Complementarity**  
   **Seymour, C. W., Liu, V. X., Iwashyna, T. J., Brunkhorst, F. M., Rea, T. D., Scherag, A., Rubenfeld, G., et al. (2016).**  
   *Assessment of Clinical Criteria for Sepsis: For the Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3).*  
   **JAMA**, 315(8), 762–774.  
   DOI: [https://doi.org/10.1001/jama.2016.0288](https://doi.org/10.1001/jama.2016.0288)  
   *Relevance:* Demonstrates across 148,907 patients with suspected infection that SIRS provides superior early inflammatory sensitivity while qSOFA provides superior organ-dysfunction specificity—justifying why our novelty includes *both* `SIRS_Score` and `qSOFA_Proxy`.

4. **[C4] Base Paper Algorithm 1 — XGBoost with Informative Missingness Indicators**  
   **Zabihi, M., Kiranyaz, S., & Gabbouj, M. (2019).**  
   *Sepsis Prediction in Intensive Care Unit Using Ensemble of XGboost Models.*  
   **2019 Computing in Cardiology (CinC), IEEE**, pp. 1–4.  
   DOI: [https://doi.org/10.22489/CinC.2019.238](https://doi.org/10.22489/CinC.2019.238)  
   *Relevance:* Demonstrates that encoding laboratory measurement presence (`*_measured`) with XGBoost achieves `0.8500` AUROC; our novelty extends this representation with coupled hemodynamic ratios to reach `0.9489` AUROC.

5. **[C5] Base Paper 1st-Place Challenge Winner — Non-Linear Feature Interactions**  
   **Morrill, J., Kormilitzin, A., Nevado-Holgado, A., Swaminathan, S., Howison, S., & Lyons, T. (2019).**  
   *The Signature-Based Model for Early Detection of Sepsis from Electronic Health Records in the Intensive Care Unit.*  
   **2019 Computing in Cardiology (CinC), IEEE** (1st Place Challenge Winner).  
   DOI: [https://doi.org/10.22489/CinC.2019.014](https://doi.org/10.22489/CinC.2019.014)  
   *Relevance:* Establishes the `0.8680` 5-fold CV AUROC Challenge winning benchmark and proves that non-linear cross-feature interactions over forward-filled ICU vitals are critical for early sepsis detection.

6. **[C6] Clinical Justification for Novelty Feature 1 (`Shock_Index = HR / SBP`)**  
   **Berger, T., Green, J., Horeczko, T., Hagar, Y., Garg, N., Suarez, A., Panacek, E., & Shapiro, N. (2013).**  
   *Shock Index and Early Recognition of Sepsis in the Emergency Department: Pilot Study.*  
   **Western Journal of Emergency Medicine**, 14(2), 168–174.  
   DOI: [https://doi.org/10.5811/westjem.2012.8.11546](https://doi.org/10.5811/westjem.2012.8.11546)  
   *Relevance:* Proves that an elevated Shock Index ($\text{HR}/\text{SBP} \ge 0.7–0.9$) identifies occult hyperlactatemia and early sepsis hours before isolated systolic hypotension occurs.

7. **[C7] Clinical Justification for Novelty Feature 2 (`Mod_Shock_Index = HR / MAP`)**  
   **Liu, Y. C., Liu, J. H., Fang, Z. A., Shan, G. L., Xu, J., Qi, Z. W., & Zhu, H. D. (2012).**  
   *Modified Shock Index and Mortality Rate of Emergency Patients.*  
   **World Journal of Emergency Medicine**, 3(2), 114–117.  
   DOI: [https://doi.org/10.5847/wjem.j.issn.1920-8642.2012.02.006](https://doi.org/10.5847/wjem.j.issn.1920-8642.2012.02.006)  
   *Relevance:* Demonstrates that `HR / MAP > 1.3` outperforms standard heart rate or blood pressure alone in predicting ICU vasopressor need and septic shock mortality.

8. **[C8] Clinical Justification for Novelty Feature 4 (`BUN_Creat_Ratio`)**  
   **Uchino, S., Kellum, J. A., Bellomo, R., Doig, G. S., Morimatsu, H., Morgera, S., Schetz, M., et al. (2005).**  
   *Acute Renal Failure in Critically Ill Patients: A Multinational, Multicenter Study.*  
   **JAMA**, 294(7), 813–818.  
   DOI: [https://doi.org/10.1001/jama.294.7.813](https://doi.org/10.1001/jama.294.7.813)  
   *Relevance:* Establishes disproportionate BUN-to-Creatinine elevation ($>20:1$) as a primary biomarker of septic prerenal hypoperfusion in critically ill ICU patients.

9. **[C9] Methodological Justification for Novelty Pillar 3 (Debiased Tree Regularisation)**  
   **Agniel, D., Kohane, I. S., & Weber, G. M. (2018).**  
   *Biases in Electronic Health Record Data Due to Processes Within the Healthcare System: Retrospective Observational Study.*  
   **BMJ**, 361, k1479.  
   DOI: [https://doi.org/10.1136/bmj.k1479](https://doi.org/10.1136/bmj.k1479)  
   *Relevance:* Demonstrates that EHR laboratory presence indicators reflect clinician workflow biases as much as patient physiology, justifying our depth-constrained L2 regularisation (`max_depth=3, reg_lambda=10.0`) to prevent overfitting.
