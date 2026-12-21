"""
Clinical Sepsis Utility Functions, 2026 Conformal Triage Engine & Calibrated Model Wrapper
PhysioNet/CinC Challenge 2019 — SepsisLab 2026 (Hospital A -> Hospital B External Validation)
"""

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


class CalibratedClassWeightedModel:
    """
    Trains an imbalanced-aware model with class weighting strictly inside the
    training fold, then calibrates log-odds strictly via 3-fold Patient_ID-grouped
    out-of-fold Platt scaling inside the training fold.
    Hospital A Calibration and Hospital B External Test are NEVER touched.
    """

    def __init__(self, base_estimator, name="Model"):
        self.base_estimator = base_estimator
        self.name = name
        self.calibrator = LogisticRegression(C=1.0, solver="lbfgs")
        self.is_fitted = False

    @staticmethod
    def _raw_logit(estimator, X):
        p = np.clip(estimator.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, X, y, groups):
        gkf = GroupKFold(n_splits=3)
        oof_logits = np.zeros((len(y), 1), dtype=np.float64)
        for tr_idx, va_idx in gkf.split(X, y, groups):
            est = clone(self.base_estimator)
            est.fit(X.iloc[tr_idx], y[tr_idx])
            oof_logits[va_idx] = self._raw_logit(est, X.iloc[va_idx])

        self.calibrator.fit(oof_logits, y)
        self.base_estimator.fit(X, y)
        self.is_fitted = True
        return self

    def predict_proba(self, X):
        logits = self._raw_logit(self.base_estimator, X)
        p1 = self.calibrator.predict_proba(logits)[:, 1]
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, threshold=0.50):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(np.int8)

    @property
    def feature_importances_(self):
        return self.base_estimator.feature_importances_


def calculate_risk_level(prob: float) -> str:
    """Categorizes calibrated sepsis probability into clinical risk tiers."""
    if not (0.0 <= prob <= 1.0):
        raise ValueError("Probability must be between 0.0 and 1.0")
    if prob >= 0.08:
        return "HIGH"
    elif prob >= 0.02:
        return "MODERATE"
    return "LOW"


def conformal_triage_decision(prob: float, t_low: float, t_high: float) -> dict:
    """
    Maps a calibrated sepsis probability into one of 3 clinically actionable
    Split Conformal Prediction triage zones:
      - {0}    -> Cleared ({0})
      - {1}    -> Sepsis Alert ({1})
      - {0, 1} -> Indeterminate ({0, 1}) — Order Labs
    """
    if not (0.0 <= prob <= 1.0):
        raise ValueError("Probability must be between 0.0 and 1.0")

    in_0 = prob <= t_high
    in_1 = prob >= t_low

    if in_0 and not in_1:
        return {
            "set": "{0}",
            "code": "CLEARED",
            "label": "Cleared ({0})",
            "action": "Continue routine ICU vital-sign telemetry.",
            "color": "green",
        }
    elif in_1 and not in_0:
        return {
            "set": "{1}",
            "code": "SEPSIS_ALERT",
            "label": "Sepsis Alert ({1})",
            "action": "Initiate Sepsis-3 hour-1 bundle: blood cultures, broad-spectrum antibiotics, lactate & fluid resuscitation.",
            "color": "red",
        }
    elif in_0 and in_1:
        return {
            "set": "{0, 1}",
            "code": "INDETERMINATE",
            "label": "Indeterminate ({0, 1}) — Order Labs",
            "action": "Model abstains under conformal uncertainty guarantee; order stat Lactate, WBC, Creatinine & clinical bedside review.",
            "color": "amber",
        }
    else:
        # Rare empty-set fallback if t_high < t_low (assign closest boundary)
        mid = 0.5 * (t_low + t_high)
        if prob >= mid:
            return {
                "set": "{1}",
                "code": "SEPSIS_ALERT",
                "label": "Sepsis Alert ({1})",
                "action": "Initiate Sepsis-3 hour-1 bundle immediately.",
                "color": "red",
            }
        return {
            "set": "{0}",
            "code": "CLEARED",
            "label": "Cleared ({0})",
            "action": "Continue routine ICU vital-sign telemetry.",
            "color": "green",
        }


def compute_sepsis_indices(vitals_and_labs: dict) -> dict:
    """
    Computes the 6 coupled hemodynamic & Sepsis-3 organ-dysfunction composite indices:
      1. Shock_Index (HR / SBP) — Berger et al. (2013)
      2. Mod_Shock_Index (HR / MAP) — Liu et al. (2012)
      3. Pulse_Pressure (SBP - DBP) — Marik et al. (2011)
      4. BUN_Creat_Ratio (BUN / Creatinine) — Uchino et al. (2005)
      5. SIRS_Score (0-4 systemic inflammatory criteria) — Bone et al. (1992)
      6. qSOFA_Proxy (0-2 bedside organ dysfunction criteria) — Singer et al. (2016), JAMA
    """
    hr = float(vitals_and_labs.get("HR", 80.0))
    sbp = max(float(vitals_and_labs.get("SBP", 120.0)), 40.0)
    map_val = max(float(vitals_and_labs.get("MAP", 80.0)), 30.0)
    dbp = float(vitals_and_labs.get("DBP", 70.0))
    temp = float(vitals_and_labs.get("Temp", 36.9))
    resp = float(vitals_and_labs.get("Resp", 16.0))
    paco2 = float(vitals_and_labs.get("PaCO2", 40.0))
    wbc = float(vitals_and_labs.get("WBC", 8.5))
    bun = float(vitals_and_labs.get("BUN", 15.0))
    creat = max(float(vitals_and_labs.get("Creatinine", 0.9)), 0.1)

    shock_index = hr / sbp
    mod_shock_index = hr / map_val
    pulse_pressure = sbp - dbp
    bun_creat_ratio = bun / creat

    sirs_temp = int(temp > 38.0 or temp < 36.0)
    sirs_hr = int(hr > 90.0)
    sirs_resp = int(resp > 20.0 or paco2 < 32.0)
    sirs_wbc = int(wbc > 12.0 or wbc < 4.0)
    sirs_score = sirs_temp + sirs_hr + sirs_resp + sirs_wbc

    qsofa_sbp = int(sbp <= 100.0)
    qsofa_resp = int(resp >= 22.0)
    qsofa_proxy = qsofa_sbp + qsofa_resp

    return {
        "Shock_Index": round(shock_index, 4),
        "Mod_Shock_Index": round(mod_shock_index, 4),
        "Pulse_Pressure": round(pulse_pressure, 2),
        "BUN_Creat_Ratio": round(bun_creat_ratio, 2),
        "SIRS_Score": int(sirs_score),
        "qSOFA_Proxy": int(qsofa_proxy),
    }
