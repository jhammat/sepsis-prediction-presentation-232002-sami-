import os
import json
import joblib
import numpy as np
import pandas as pd
import shap
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from utils import calculate_risk_level, compute_sepsis_indices, conformal_triage_decision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Folder where the research CSVs live (works both locally in ../data and inside Docker in ./data)
DATA_DIR = os.environ.get(
    "DATA_DIR",
    os.path.join(BASE_DIR, "data")
    if os.path.isdir(os.path.join(BASE_DIR, "data"))
    else os.path.abspath(os.path.join(BASE_DIR, "..", "data")),
)
MODEL_PATH = os.path.join(BASE_DIR, "sepsis_prediction_model.pkl")

# Flask app serving the trained 2026 SepsisLab ML model to the PHP REST API
app = Flask(__name__)
CORS(app)

# Clinical metadata for all 38 raw physiological variables so the UI is human-centered & medically accurate
CLINICAL_SCHEMA = [
    # Vital Signs (7)
    {"key": "HR", "label": "Heart Rate (HR)", "unit": "bpm", "category": "vitals", "min": 30, "max": 220, "step": 1, "normal": "60 – 90 bpm", "desc": "Ventricular beats per minute; >90 bpm triggers SIRS tachycardia criterion"},
    {"key": "O2Sat", "label": "Oxygen Saturation (SpO2)", "unit": "%", "category": "vitals", "min": 50, "max": 100, "step": 0.5, "normal": "95 – 100%", "desc": "Peripheral arterial hemoglobin oxygen saturation"},
    {"key": "Temp", "label": "Body Temperature", "unit": "°C", "category": "vitals", "min": 33.0, "max": 42.0, "step": 0.1, "normal": "36.5 – 37.5 °C", "desc": "Core temperature; >38.0°C (fever) or <36.0°C (hypothermia) triggers SIRS"},
    {"key": "SBP", "label": "Systolic BP (SBP)", "unit": "mmHg", "category": "vitals", "min": 40, "max": 240, "step": 1, "normal": "100 – 130 mmHg", "desc": "Peak arterial pressure; <=100 mmHg triggers qSOFA hypotension criterion"},
    {"key": "MAP", "label": "Mean Arterial Pressure (MAP)", "unit": "mmHg", "category": "vitals", "min": 30, "max": 180, "step": 1, "normal": "70 – 100 mmHg", "desc": "Organ perfusion pressure; <65 mmHg indicates septic hypoperfusion"},
    {"key": "DBP", "label": "Diastolic BP (DBP)", "unit": "mmHg", "category": "vitals", "min": 20, "max": 150, "step": 1, "normal": "60 – 85 mmHg", "desc": "Minimum arterial pressure during cardiac relaxation"},
    {"key": "Resp", "label": "Respiration Rate", "unit": "breaths/min", "category": "vitals", "min": 4, "max": 60, "step": 1, "normal": "12 – 20 /min", "desc": ">20/min triggers SIRS tachypnea; >=22/min triggers qSOFA"},

    # Key Sepsis Labs (Primary - 11)
    {"key": "Lactate", "label": "Serum Lactate", "unit": "mmol/L", "category": "labs_primary", "min": 0.3, "max": 20.0, "step": 0.1, "normal": "0.5 – 2.0 mmol/L", "desc": "Primary cellular hypoxia & septic shock biomarker (>2.0 mmol/L abnormal)"},
    {"key": "WBC", "label": "White Blood Cells (WBC)", "unit": "10³/µL", "category": "labs_primary", "min": 0.5, "max": 50.0, "step": 0.2, "normal": "4.0 – 12.0 10³/µL", "desc": "Leukocyte count; >12 or <4 triggers SIRS systemic inflammation"},
    {"key": "Creatinine", "label": "Serum Creatinine", "unit": "mg/dL", "category": "labs_primary", "min": 0.2, "max": 12.0, "step": 0.1, "normal": "0.6 – 1.2 mg/dL", "desc": "Renal filtration marker in SOFA organ dysfunction score"},
    {"key": "BUN", "label": "Blood Urea Nitrogen (BUN)", "unit": "mg/dL", "category": "labs_primary", "min": 2, "max": 150, "step": 1, "normal": "7 – 20 mg/dL", "desc": "Elevated in renal hypoperfusion and protein catabolism"},
    {"key": "Platelets", "label": "Platelet Count", "unit": "10³/µL", "category": "labs_primary", "min": 10, "max": 800, "step": 5, "normal": "150 – 400 10³/µL", "desc": "Coagulation marker in SOFA; <150 indicates thrombocytopenia"},
    {"key": "Bilirubin_total", "label": "Total Bilirubin", "unit": "mg/dL", "category": "labs_primary", "min": 0.1, "max": 25.0, "step": 0.1, "normal": "0.2 – 1.2 mg/dL", "desc": "Hepatic dysfunction marker in SOFA score"},
    {"key": "FiO2", "label": "Fraction Inspired O2 (FiO2)", "unit": "ratio", "category": "labs_primary", "min": 0.21, "max": 1.0, "step": 0.05, "normal": "0.21 (room air)", "desc": "Supplemental oxygen fraction delivered to patient"},
    {"key": "pH", "label": "Arterial Blood pH", "unit": "pH", "category": "labs_primary", "min": 6.80, "max": 7.70, "step": 0.01, "normal": "7.35 – 7.45", "desc": "Acid-base status; <7.35 indicates acidemia"},
    {"key": "PaCO2", "label": "Arterial PaCO2", "unit": "mmHg", "category": "labs_primary", "min": 15, "max": 100, "step": 1, "normal": "35 – 45 mmHg", "desc": "<32 mmHg indicates hyperventilation (SIRS criterion)"},
    {"key": "Glucose", "label": "Serum Glucose", "unit": "mg/dL", "category": "labs_primary", "min": 30, "max": 600, "step": 2, "normal": "70 – 140 mg/dL", "desc": "Stress hyperglycemia is common during early sepsis"},
    {"key": "BaseExcess", "label": "Base Excess (Excluded in Debiased Model)", "unit": "mmol/L", "category": "labs_primary", "min": -25, "max": 20, "step": 0.5, "normal": "-2.0 – +2.0 mmol/L", "desc": "Hospital-shifted ABG variable (10.4% in Hosp A vs 0.2% in Hosp B; excluded from debiased inference)"},

    # Extended Laboratory Panel (13)
    {"key": "HCO3", "label": "Bicarbonate (HCO3)", "unit": "mmol/L", "category": "labs_extended", "min": 5, "max": 45, "step": 1, "normal": "22 – 28 mmol/L", "desc": "Venous/arterial bicarbonate buffer"},
    {"key": "SaO2", "label": "Arterial O2 Sat (SaO2)", "unit": "%", "category": "labs_extended", "min": 50, "max": 100, "step": 0.5, "normal": "95 – 100%", "desc": "Direct arterial blood gas oxygen saturation"},
    {"key": "AST", "label": "Aspartate Transaminase (AST)", "unit": "IU/L", "category": "labs_extended", "min": 5, "max": 2000, "step": 5, "normal": "10 – 40 IU/L", "desc": "Hepatic transaminase enzyme"},
    {"key": "Alkalinephos", "label": "Alkaline Phosphatase", "unit": "IU/L", "category": "labs_extended", "min": 20, "max": 800, "step": 5, "normal": "40 – 130 IU/L", "desc": "Hepatobiliary enzyme"},
    {"key": "Calcium", "label": "Serum Calcium", "unit": "mg/dL", "category": "labs_extended", "min": 4.0, "max": 14.0, "step": 0.1, "normal": "8.5 – 10.2 mg/dL", "desc": "Total serum calcium"},
    {"key": "Chloride", "label": "Serum Chloride", "unit": "mmol/L", "category": "labs_extended", "min": 75, "max": 135, "step": 1, "normal": "96 – 106 mmol/L", "desc": "Extracellular electrolyte"},
    {"key": "Magnesium", "label": "Serum Magnesium", "unit": "mg/dL", "category": "labs_extended", "min": 0.8, "max": 5.0, "step": 0.1, "normal": "1.7 – 2.2 mg/dL", "desc": "Intracellular cation"},
    {"key": "Phosphate", "label": "Serum Phosphate", "unit": "mg/dL", "category": "labs_extended", "min": 0.5, "max": 12.0, "step": 0.1, "normal": "2.5 – 4.5 mg/dL", "desc": "Inorganic phosphorus"},
    {"key": "Potassium", "label": "Serum Potassium", "unit": "mmol/L", "category": "labs_extended", "min": 2.0, "max": 8.0, "step": 0.1, "normal": "3.5 – 5.0 mmol/L", "desc": "Cardiac-critical electrolyte"},
    {"key": "Hct", "label": "Hematocrit (Hct)", "unit": "%", "category": "labs_extended", "min": 15, "max": 60, "step": 0.5, "normal": "36 – 48%", "desc": "Packed red blood cell volume percentage"},
    {"key": "Hgb", "label": "Hemoglobin (Hgb)", "unit": "g/dL", "category": "labs_extended", "min": 5.0, "max": 20.0, "step": 0.2, "normal": "12.0 – 16.5 g/dL", "desc": "Oxygen-carrying protein concentration"},
    {"key": "PTT", "label": "Partial Thromboplastin Time", "unit": "sec", "category": "labs_extended", "min": 18, "max": 150, "step": 1, "normal": "25 – 35 sec", "desc": "Coagulation cascade clotting time"},
    {"key": "Fibrinogen", "label": "Fibrinogen", "unit": "mg/dL", "category": "labs_extended", "min": 50, "max": 900, "step": 10, "normal": "200 – 400 mg/dL", "desc": "Acute-phase clotting factor"},

    # Demographics & ICU Timeline (7)
    {"key": "Age", "label": "Patient Age", "unit": "years", "category": "demographics", "min": 18, "max": 100, "step": 1, "normal": "Adult ICU", "desc": "Patient age at ICU admission"},
    {"key": "Gender", "label": "Biological Sex (0=F, 1=M)", "unit": "0/1", "category": "demographics", "min": 0, "max": 1, "step": 1, "normal": "0 or 1", "desc": "0 = Female, 1 = Male"},
    {"key": "ICULOS", "label": "ICU Length of Stay (ICULOS)", "unit": "hours", "category": "demographics", "min": 1, "max": 336, "step": 1, "normal": "1 – 336 hrs", "desc": "Hours elapsed since ICU admission (Top global SHAP driver)"},
    {"key": "Hour", "label": "Chart Hour Index (Reference)", "unit": "hr", "category": "demographics", "min": 0, "max": 336, "step": 1, "normal": "0 – 336 hr", "desc": "Sequential hourly chart timestamp (redundant with ICULOS; debiased)"},
    {"key": "HospAdmTime", "label": "Hospital-to-ICU Time (Reference)", "unit": "hours", "category": "demographics", "min": -500, "max": 0, "step": 1, "normal": "<= 0 hrs", "desc": "Hospital-specific EHR offset (excluded from debiased inference)"},
    {"key": "Unit1", "label": "Medical ICU (MICU — Reference)", "unit": "0/1", "category": "demographics", "min": 0, "max": 1, "step": 1, "normal": "0 or 1", "desc": "Hospital-specific unit coding (flips correlation A->B; excluded from debiased inference)"},
    {"key": "Unit2", "label": "Surgical ICU (SICU — Reference)", "unit": "0/1", "category": "demographics", "min": 0, "max": 1, "step": 1, "normal": "0 or 1", "desc": "Hospital-specific unit coding (flips correlation A->B; excluded from debiased inference)"},
]

SCHEMA_LABEL_MAP = {item["key"]: item for item in CLINICAL_SCHEMA}
EXTRA_RATIO_LABELS = {
    "Shock_Index": {"label": "Shock Index (HR / SBP)", "unit": "ratio"},
    "Mod_Shock_Index": {"label": "Modified Shock Index (HR / MAP)", "unit": "ratio"},
    "Pulse_Pressure": {"label": "Pulse Pressure (SBP − DBP)", "unit": "mmHg"},
    "BUN_Creat_Ratio": {"label": "BUN / Creatinine Ratio", "unit": "ratio"},
    "SIRS_Score": {"label": "SIRS Inflammatory Score", "unit": "/4"},
    "qSOFA_Proxy": {"label": "Bedside qSOFA Proxy", "unit": "/2"},
}

# 2025/2026 Peer-Reviewed Literature Review Framing (IEEE Access 2026 Standard)
LITERATURE_REVIEW = [
    {
        "id": "C1",
        "authors": "Primary 2025 Methodological Base Paper (Conformal Early Sepsis Prediction)",
        "year": 2025,
        "title": "Time-Series Deep Learning and Conformal Prediction for Improved Early Sepsis Detection",
        "venue": "PubMed Central (PMC12174992), May 2025",
        "doi": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12174992/",
        "role": "Primary 2025 Base Paper (Conformal Triage)",
        "finding": "Demonstrated that distribution-free Split Conformal Prediction wraps sepsis classifiers with finite-sample coverage guarantees and abstains on uncertain borderline patients to drastically reduce ICU alarm fatigue."
    },
    {
        "id": "C2",
        "authors": "González Garcés, M., et al.",
        "year": 2026,
        "title": "External Validation and Generalization Gaps in Machine Learning Models for Early Sepsis Prediction",
        "venue": "Frontiers in Digital Health, 2026",
        "doi": "https://doi.org/10.3389/fdgth.2026.1794922",
        "role": "Supporting 2026 Research Gap Review",
        "finding": "Identified lack of strict cross-hospital external validation, synthetic test-set balancing bias, and EHR workflow shortcut learning as the leading barriers preventing clinical deployment of ICU sepsis models."
    },
    {
        "id": "C3",
        "authors": "Valan, A. S., et al.",
        "year": 2025,
        "title": "Cross-Hospital External Validation and Calibration Drift of Automated Sepsis Warning Systems",
        "venue": "npj Digital Medicine, 2025",
        "doi": "https://doi.org/10.1038/s41746-025-01664-5",
        "role": "Supporting 2025 External Validation Benchmark",
        "finding": "Proved that models reliant on hospital-specific laboratory ordering frequencies suffer severe AUROC and calibration collapse under inter-hospital transfer—directly motivating our Hospital A -> Hospital B debiasing ablation."
    },
    {
        "id": "C4",
        "authors": "Reyna, M. A., Josef, C. S., Jeter, R., Shashikumar, S. P., Westover, M. B., Nemati, S., Clifford, G. D., & Sharma, A.",
        "year": 2020,
        "title": "Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019",
        "venue": "Critical Care Medicine, 48(2), 210–217 (PhysioNet Benchmark)",
        "doi": "https://doi.org/10.13026/v64v-d857",
        "role": "Benchmark Dataset & Official Utility Score",
        "finding": "Established the 40,336-patient multi-center ICU dataset (Beth Israel Deaconess Hospital A & Emory University Hospital B) and the official piecewise-linear clinical Utility Score."
    },
    {
        "id": "C5",
        "authors": "Agniel, D., Kohane, I. S., & Weber, G. M.",
        "year": 2018,
        "title": "Biases in Electronic Health Record Data Due to Processes Within the Healthcare System",
        "venue": "BMJ, 361, k1479",
        "doi": "https://doi.org/10.1136/bmj.k1479",
        "role": "EHR Workflow Bias Theoretical Foundation",
        "finding": "Showed that EHR lab-ordering timestamps and presence flags encode institutional workflow habits rather than patient biology, explaining the -6.93% cross-hospital AUROC collapse we observed when including *_measured flags."
    },
    {
        "id": "C6",
        "authors": "Singer, M., Deutschman, C. S., Seymour, C. W., Shankar-Hari, M., Annane, D., Bauer, M., et al.",
        "year": 2016,
        "title": "The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3)",
        "venue": "JAMA, 315(8), 801–810",
        "doi": "https://doi.org/10.1001/jama.2016.0287",
        "role": "Clinical Foundation for qSOFA & Organ Dysfunction",
        "finding": "Defined sepsis around acute organ dysfunction and bedside qSOFA (SBP <= 100 mmHg, Resp >= 22/min), grounding our universal physiological qSOFA_Proxy feature."
    },
    {
        "id": "C7",
        "authors": "Seymour, C. W., Liu, V. X., Iwashyna, T. J., Brunkhorst, F. M., Rea, T. D., et al.",
        "year": 2016,
        "title": "Assessment of Clinical Criteria for Sepsis: For Sepsis-3",
        "venue": "JAMA, 315(8), 762–774",
        "doi": "https://doi.org/10.1001/jama.2016.0288",
        "role": "Justification for Joint SIRS + qSOFA Features",
        "finding": "Demonstrated across 148,907 patients that SIRS provides early inflammatory sensitivity while qSOFA provides organ-failure specificity—motivating our joint SIRS_Score + qSOFA_Proxy features."
    },
    {
        "id": "C8",
        "authors": "Berger, T., Green, J., Horeczko, T., Hagar, Y., Garg, N., Suarez, A., Panacek, E., & Shapiro, N.",
        "year": 2013,
        "title": "Shock Index and Early Recognition of Sepsis in the Emergency Department",
        "venue": "Western Journal of Emergency Medicine, 14(2), 168–174",
        "doi": "https://doi.org/10.5811/westjem.2012.8.11546",
        "role": "Physiological Ratio: Shock Index (HR/SBP)",
        "finding": "Established that Shock Index (HR/SBP >= 0.7–0.9) detects occult hyperlactatemia and compensated sepsis hours before isolated systolic hypotension."
    },
    {
        "id": "C9",
        "authors": "Liu, Y. C., Liu, J. H., Fang, Z. A., Shan, G. L., Xu, J., Qi, Z. W., & Zhu, H. D.",
        "year": 2012,
        "title": "Modified Shock Index and Mortality Rate of Emergency Patients",
        "venue": "World Journal of Emergency Medicine, 3(2), 114–117",
        "doi": "https://doi.org/10.5847/wjem.j.issn.1920-8642.2012.02.006",
        "role": "Physiological Ratio: Modified Shock Index (HR/MAP)",
        "finding": "Proved that HR/MAP (>1.3) outperforms isolated vitals in predicting ICU vasopressor need and septic mortality—ranking #7 in our global TreeSHAP audit on Hospital B."
    },
    {
        "id": "C10",
        "authors": "Uchino, S., Kellum, J. A., Bellomo, R., Doig, G. S., Morimatsu, H., Morgera, S., et al.",
        "year": 2005,
        "title": "Acute Renal Failure in Critically Ill Patients: A Multinational, Multicenter Study",
        "venue": "JAMA, 294(7), 813–818",
        "doi": "https://doi.org/10.1001/jama.294.7.813",
        "role": "Physiological Ratio: BUN/Creatinine Ratio",
        "finding": "Established disproportionate BUN-to-Creatinine elevation (>20:1) as an early biomarker of septic prerenal hypoperfusion and acute kidney injury."
    },
]


# Helper to load our saved research CSV files from the data/ folder
def read_csv_records(filename):
    p = os.path.join(DATA_DIR, filename)
    if os.path.exists(p):
        return pd.read_csv(p).to_dict(orient="records")
    return []


def load_bundle():
    return joblib.load(MODEL_PATH)


BUNDLE = load_bundle()
NOVELTY_ABLATION = read_csv_records("novelty_ablation_study.csv")

# Initialize fast TreeSHAP explainer once at startup for live patient-level explanations
try:
    XGB_BASE_FOR_SHAP = BUNDLE["models"]["XGBoost"].base_estimator
    SHAP_EXPLAINER = shap.TreeExplainer(XGB_BASE_FOR_SHAP)
except Exception:
    SHAP_EXPLAINER = None


def build_feature_row(patient_dict):
    """
    Constructs the 39-feature Domain-Debiased Physiological Vector:
      - 33 universal clinical variables (vitals, labs, age, gender, ICULOS)
      - 6 coupled Sepsis-3 & SIRS hemodynamic/organ-dysfunction ratios
      - ZERO hospital-specific *_measured flags and ZERO shifted admin columns
    """
    medians = BUNDLE.get("feature_medians", {})
    data = {}

    for k, v in patient_dict.items():
        if v is not None and v != "":
            try:
                data[k] = float(v)
            except (ValueError, TypeError):
                pass

    for col, med in medians.items():
        if col not in data or pd.isnull(data[col]):
            data[col] = float(med)

    indices = compute_sepsis_indices(data)
    data.update(indices)

    hr = float(data["HR"])
    sbp = max(float(data["SBP"]), 40.0)
    temp = float(data["Temp"])
    resp = float(data["Resp"])
    paco2 = float(data["PaCO2"])
    wbc = float(data["WBC"])

    sirs_temp = int(temp > 38.0 or temp < 36.0)
    sirs_hr = int(hr > 90.0)
    sirs_resp = int(resp > 20.0 or paco2 < 32.0)
    sirs_wbc = int(wbc > 12.0 or wbc < 4.0)
    qsofa_sbp = int(sbp <= 100.0)
    qsofa_resp = int(resp >= 22.0)

    clinical_breakdown = {
        "Shock_Index": round(float(data["Shock_Index"]), 3),
        "Shock_Status": "Elevated (>0.9 Shock Risk)" if data["Shock_Index"] > 0.9 else ("Borderline (0.7–0.9)" if data["Shock_Index"] > 0.7 else "Normal (0.5–0.7)"),
        "Mod_Shock_Index": round(float(data["Mod_Shock_Index"]), 3),
        "Mod_Shock_Status": "Elevated (>1.3)" if data["Mod_Shock_Index"] > 1.3 else "Normal (<=1.3)",
        "Pulse_Pressure": round(float(data["Pulse_Pressure"]), 1),
        "Pulse_Pressure_Status": "Narrow (<30 mmHg)" if data["Pulse_Pressure"] < 30 else ("Wide (>60 mmHg)" if data["Pulse_Pressure"] > 60 else "Normal (30–60 mmHg)"),
        "BUN_Creat_Ratio": round(float(data["BUN_Creat_Ratio"]), 2),
        "BUN_Creat_Status": "Prerenal Azotemia (>20:1)" if data["BUN_Creat_Ratio"] > 20 else "Normal (10–20:1)",
        "SIRS_Score": int(data["SIRS_Score"]),
        "SIRS_Positive": int(data["SIRS_Score"]) >= 2,
        "SIRS_Criteria": {
            "Temp (<36°C or >38°C)": bool(sirs_temp),
            "Heart Rate (>90 bpm)": bool(sirs_hr),
            "Resp (>20/min or PaCO2<32)": bool(sirs_resp),
            "WBC (<4k or >12k)": bool(sirs_wbc),
        },
        "qSOFA_Proxy": int(data["qSOFA_Proxy"]),
        "qSOFA_Positive": int(data["qSOFA_Proxy"]) >= 2,
        "qSOFA_Criteria": {
            "Hypotension (SBP <=100 mmHg)": bool(qsofa_sbp),
            "Tachypnea (Resp >=22/min)": bool(qsofa_resp),
        },
        "Debiased_Mode": "Zero EHR Lab Flags (39 Universal Physiological Features)",
    }

    row_df = pd.DataFrame([data]).reindex(columns=BUNDLE["feature_columns"], fill_value=0.0).astype(float)
    return row_df, data, clinical_breakdown


def compute_local_shap_drivers(row_df, full_data):
    """Computes patient-level local TreeSHAP risk drivers (positive = increases sepsis risk)."""
    feature_cols = BUNDLE["feature_columns"]
    medians = BUNDLE.get("feature_medians", {})

    if SHAP_EXPLAINER is not None:
        sv = SHAP_EXPLAINER.shap_values(row_df)
        if isinstance(sv, list):
            sv = sv[1]
        sv_arr = np.asarray(sv).reshape(-1)
        drivers = []
        for col, s_val in zip(feature_cols, sv_arr):
            meta = SCHEMA_LABEL_MAP.get(col) or EXTRA_RATIO_LABELS.get(col) or {"label": col, "unit": ""}
            val = float(full_data.get(col, 0.0))
            med = float(medians.get(col, 0.0))
            drivers.append({
                "key": col,
                "label": meta["label"],
                "value": round(val, 2),
                "baseline": round(med, 2),
                "unit": meta.get("unit", ""),
                "shap_value": round(float(s_val), 4),
                "direction": "Increases sepsis risk" if s_val > 0 else "Protective / lowers risk",
                "impact_score": round(abs(float(s_val)), 4),
            })
        drivers.sort(key=lambda x: -x["impact_score"])
        return drivers[:7]

    # Fallback deviation ranking if TreeSHAP is unavailable
    drivers = []
    for col in feature_cols:
        meta = SCHEMA_LABEL_MAP.get(col) or EXTRA_RATIO_LABELS.get(col) or {"label": col, "unit": ""}
        val = float(full_data.get(col, 0.0))
        med = float(medians.get(col, 0.0))
        rel_dev = abs(val - med) / max(abs(med), 1.0)
        drivers.append({
            "key": col,
            "label": meta["label"],
            "value": round(val, 2),
            "baseline": round(med, 2),
            "unit": meta.get("unit", ""),
            "shap_value": round(rel_dev, 4),
            "direction": "Above baseline" if val > med else "Below baseline",
            "impact_score": round(rel_dev, 4),
        })
    drivers.sort(key=lambda x: -x["impact_score"])
    return drivers[:7]


# Root endpoint so hitting port 5000 directly shows service info instead of a 404
@app.route("/")
def index():
    return jsonify({
        "service": "SepsisLab 2026 Python ML Inference Engine",
        "status": "running",
        "architecture": "Next.js UI -> PHP 8.3 REST API -> Python ML Engine",
        "endpoints": ["/api/health", "/api/metadata", "/api/predict", "/api/predict-batch"],
    })


# Health check endpoint - PHP backend and Docker healthcheck call this
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "version": BUNDLE.get("version"),
        "model": BUNDLE.get("model_name"),
        "n_features": BUNDLE.get("n_features"),
        "test_set_smote_applied": BUNDLE.get("pipeline_audit", {}).get("test_set_smote_applied", False),
    })


@app.route("/api/metadata", methods=["GET"])
def get_metadata():
    medians = BUNDLE.get("feature_medians", {})
    schema_with_defaults = []
    for item in CLINICAL_SCHEMA:
        col = item["key"]
        entry = dict(item)
        entry["default"] = round(float(medians.get(col, 0.0)), 2)
        entry["excluded_debiased"] = col in BUNDLE.get("excluded_biased_features", [])
        schema_with_defaults.append(entry)

    shap_imp = BUNDLE.get("shap_global_importance", {})
    xgb_imp = BUNDLE.get("xgb_feature_importances", {})
    lgb_imp = BUNDLE.get("lgb_feature_importances", {})
    rf_imp = BUNDLE.get("rf_feature_importances", {})

    top_shap = sorted(shap_imp.items(), key=lambda x: -x[1])[:15]
    top_xgb = sorted(xgb_imp.items(), key=lambda x: -x[1])[:15]
    top_lgb = sorted(lgb_imp.items(), key=lambda x: -x[1])[:15]
    top_rf = sorted(rf_imp.items(), key=lambda x: -x[1])[:15]

    return jsonify({
        "version": BUNDLE.get("version"),
        "dataset": BUNDLE.get("dataset"),
        "base_paper": BUNDLE.get("base_paper"),
        "n_records_total": BUNDLE.get("n_records_total"),
        "n_patients_total": BUNDLE.get("n_patients_total"),
        "n_records_hosp_a_train": BUNDLE.get("n_records_hosp_a_train"),
        "n_patients_hosp_a_train": BUNDLE.get("n_patients_hosp_a_train"),
        "n_records_hosp_a_cal": BUNDLE.get("n_records_hosp_a_cal"),
        "n_patients_hosp_a_cal": BUNDLE.get("n_patients_hosp_a_cal"),
        "n_records_hosp_b_test": BUNDLE.get("n_records_hosp_b_test"),
        "n_patients_hosp_b_test": BUNDLE.get("n_patients_hosp_b_test"),
        "n_features": BUNDLE.get("n_features"),
        "default_utility_threshold": BUNDLE.get("default_utility_threshold", 0.03),
        "best_model": BUNDLE.get("model_name"),
        "pipeline_audit": BUNDLE.get("pipeline_audit", {}),
        "conformal": BUNDLE.get("conformal", {}),
        "schema": schema_with_defaults,
        "ablation_2026": read_csv_records("ablation_2026_results.csv"),
        "conformal_triage_results": read_csv_records("conformal_triage_results.csv"),
        "ehr_workflow_shift": read_csv_records("ehr_workflow_shift.csv")[:12],
        "model_comparison": read_csv_records("model_comparison_results.csv"),
        "base_paper_benchmarks": read_csv_records("base_paper_benchmark_comparison.csv"),
        "confusion_matrix": read_csv_records("confusion_matrix_analysis.csv"),
        "overfitting": read_csv_records("overfitting_analysis.csv"),
        "novelty_ablation": read_csv_records("novelty_ablation_study.csv"),
        "dca_curve": BUNDLE.get("dca_curve", {}),
        "top_features": {
            "TreeSHAP (Hospital B)": [{"feature": k, "importance": round(v, 4)} for k, v in top_shap],
            "XGBoost": [{"feature": k, "importance": round(v, 4)} for k, v in top_xgb],
            "LightGBM": [{"feature": k, "importance": round(v, 4)} for k, v in top_lgb],
            "Random Forest": [{"feature": k, "importance": round(v, 4)} for k, v in top_rf],
        },
        "literature_review": LITERATURE_REVIEW,
        "sample_test_records": BUNDLE.get("sample_test_records", []),
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True) or {}
    features = payload.get("features", {})
    default_t = float(BUNDLE.get("default_utility_threshold", 0.03))
    threshold = float(payload.get("threshold", default_t))
    threshold = max(0.005, min(0.50, threshold))
    alpha = float(payload.get("alpha", 0.10))
    alpha_key = "alpha_0.05" if abs(alpha - 0.05) < 0.025 else "alpha_0.10"

    row_df, full_data, clinical_breakdown = build_feature_row(features)

    models_dict = BUNDLE.get("models", {})
    predictions = {}

    for m_name in ["XGBoost", "LightGBM", "Random Forest"]:
        if m_name not in models_dict:
            continue
        proba = float(models_dict[m_name].predict_proba(row_df)[0][1])
        pred = int(proba >= threshold)
        risk_tier = calculate_risk_level(proba)
        predictions[m_name] = {
            "model": f"{m_name} (Debiased)",
            "prediction": pred,
            "label": BUNDLE["class_names"][pred],
            "probability": round(proba, 5),
            "probability_pct": round(proba * 100.0, 2),
            "risk_tier": risk_tier,
            "confidence": round(max(proba, 1.0 - proba) * 100.0, 2),
            "threshold_used": round(threshold, 4),
        }

    # 3-Model Debiased Consensus Ensemble (XGBoost + LightGBM + Random Forest)
    probs_list = [predictions[m]["probability"] for m in ["XGBoost", "LightGBM", "Random Forest"] if m in predictions]
    ens_proba = float(np.mean(probs_list)) if probs_list else 0.0
    ens_pred = int(ens_proba >= threshold)
    ens_tier = calculate_risk_level(ens_proba)

    # Split Conformal Prediction Triage State (calibrated on untouched Hospital A Calibration)
    conf_ens_dict = BUNDLE.get("conformal", {}).get("Debiased Ensemble (XGB+LGB+RF)", {})
    conf_active = conf_ens_dict.get(alpha_key) or conf_ens_dict.get("alpha_0.10", {"t_low": 0.0107, "t_high": 0.0357, "alpha": 0.10, "target_coverage": 0.90})
    triage_active = conformal_triage_decision(ens_proba, conf_active["t_low"], conf_active["t_high"])

    triage_all_alphas = {}
    for a_k, c_cfg in conf_ens_dict.items():
        dec = conformal_triage_decision(ens_proba, c_cfg["t_low"], c_cfg["t_high"])
        triage_all_alphas[a_k] = {
            **dec,
            "alpha": c_cfg["alpha"],
            "target_coverage": c_cfg["target_coverage"],
            "empirical_coverage_hosp_b": c_cfg.get("empirical_coverage"),
            "t_low": c_cfg["t_low"],
            "t_high": c_cfg["t_high"],
            "false_alarm_reduction_pct": c_cfg.get("false_alarm_reduction_vs_matched_pct"),
        }

    predictions["Ensemble Consensus"] = {
        "model": "Debiased Ensemble (XGB + LGB + RF)",
        "prediction": ens_pred,
        "label": BUNDLE["class_names"][ens_pred],
        "probability": round(ens_proba, 5),
        "probability_pct": round(ens_proba * 100.0, 2),
        "risk_tier": ens_tier,
        "confidence": round(max(ens_proba, 1.0 - ens_proba) * 100.0, 2),
        "threshold_used": round(threshold, 4),
        "conformal_triage": triage_active["label"],
    }

    drivers = compute_local_shap_drivers(row_df, full_data)
    preds_vals = [predictions[m]["prediction"] for m in ["XGBoost", "LightGBM", "Random Forest"] if m in predictions]
    models_agree = len(set(preds_vals)) == 1 if preds_vals else True

    return jsonify({
        "predictions": predictions,
        "conformal_triage": {
            **triage_active,
            "alpha": conf_active["alpha"],
            "target_coverage": conf_active["target_coverage"],
            "empirical_coverage_hosp_b": conf_active.get("empirical_coverage"),
            "t_low": conf_active["t_low"],
            "t_high": conf_active["t_high"],
            "false_alarm_reduction_pct": conf_active.get("false_alarm_reduction_vs_matched_pct"),
            "ensemble_probability": round(ens_proba, 5),
            "ensemble_probability_pct": round(ens_proba * 100.0, 2),
        },
        "conformal_all_alphas": triage_all_alphas,
        "models_agree": models_agree,
        "clinical_indices": clinical_breakdown,
        "top_drivers": drivers,
    })


@app.route("/api/predict-batch", methods=["POST"])
def predict_batch():
    payload = request.get_json(force=True) or {}
    default_t = float(BUNDLE.get("default_utility_threshold", 0.03))
    threshold = float(payload.get("threshold", default_t))
    alpha = float(payload.get("alpha", 0.10))
    alpha_key = "alpha_0.05" if abs(alpha - 0.05) < 0.025 else "alpha_0.10"
    records = payload.get("records") or BUNDLE.get("sample_test_records", [])

    models_dict = BUNDLE.get("models", {})
    conf_cfg = BUNDLE.get("conformal", {}).get("Debiased Ensemble (XGB+LGB+RF)", {}).get(alpha_key, {"t_low": 0.0107, "t_high": 0.0357})

    out_rows = []
    xgb_correct = 0
    lgb_correct = 0
    rf_correct = 0
    ens_correct = 0
    triage_counts = {"CLEARED": 0, "INDETERMINATE": 0, "SEPSIS_ALERT": 0}

    for rec in records:
        feats = rec.get("features", {})
        actual = int(rec.get("actual_label", 0))
        row_df, _, clin = build_feature_row(feats)

        xgb_prob = float(models_dict["XGBoost"].predict_proba(row_df)[0][1])
        lgb_prob = float(models_dict["LightGBM"].predict_proba(row_df)[0][1])
        rf_prob = float(models_dict["Random Forest"].predict_proba(row_df)[0][1])
        ens_prob = (xgb_prob + lgb_prob + rf_prob) / 3.0

        xgb_pred = int(xgb_prob >= threshold)
        lgb_pred = int(lgb_prob >= threshold)
        rf_pred = int(rf_prob >= threshold)
        ens_pred = int(ens_prob >= threshold)

        triage = conformal_triage_decision(ens_prob, conf_cfg["t_low"], conf_cfg["t_high"])
        triage_counts[triage["code"]] = triage_counts.get(triage["code"], 0) + 1

        if xgb_pred == actual:
            xgb_correct += 1
        if lgb_pred == actual:
            lgb_correct += 1
        if rf_pred == actual:
            rf_correct += 1
        if ens_pred == actual:
            ens_correct += 1

        out_rows.append({
            "id": rec.get("id", "EMORY-B"),
            "hospital": rec.get("hospital", "Hospital B (Emory)"),
            "actual_label": actual,
            "actual_text": "Sepsis (1)" if actual == 1 else "No Sepsis (0)",
            "HR": feats.get("HR"),
            "SBP": feats.get("SBP"),
            "Temp": feats.get("Temp"),
            "Resp": feats.get("Resp"),
            "WBC": feats.get("WBC"),
            "Lactate": feats.get("Lactate"),
            "ICULOS": feats.get("ICULOS"),
            "SIRS_Score": clin["SIRS_Score"],
            "Shock_Index": clin["Shock_Index"],
            "xgb_prob": round(xgb_prob * 100.0, 2),
            "xgb_pred": xgb_pred,
            "lgb_prob": round(lgb_prob * 100.0, 2),
            "lgb_pred": lgb_pred,
            "rf_prob": round(rf_prob * 100.0, 2),
            "rf_pred": rf_pred,
            "ens_prob": round(ens_prob * 100.0, 2),
            "ens_pred": ens_pred,
            "conformal_code": triage["code"],
            "conformal_label": triage["label"],
            "conformal_set": triage["set"],
            "features": feats,
        })

    total = max(len(out_rows), 1)
    return jsonify({
        "total": len(out_rows),
        "alpha": alpha,
        "threshold": round(threshold, 4),
        "xgb_accuracy": round(xgb_correct / total * 100.0, 2),
        "lgb_accuracy": round(lgb_correct / total * 100.0, 2),
        "rf_accuracy": round(rf_correct / total * 100.0, 2),
        "ens_accuracy": round(ens_correct / total * 100.0, 2),
        "triage_counts": triage_counts,
        "rows": out_rows,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting SepsisLab 2026 Conformalized Sepsis Triage Server on http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
