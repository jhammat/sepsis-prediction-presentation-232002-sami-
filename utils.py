"""
Clinical Sepsis Utility Functions & Novelty Composite Index Engine
PhysioNet/CinC Challenge 2019 — DevOps Lab
"""


def calculate_risk_level(prob: float) -> str:
    """Categorizes sepsis probability into clinical risk tiers."""
    if not (0.0 <= prob <= 1.0):
        raise ValueError("Probability must be between 0.0 and 1.0")
    if prob >= 0.50:
        return "HIGH"
    elif prob >= 0.25:
        return "MODERATE"
    return "LOW"


def compute_sepsis_indices(vitals_and_labs: dict) -> dict:
    """
    Computes the 6 coupled hemodynamic & Sepsis-3 organ-dysfunction composite indices
    (Research Novelty over uncoupled raw PhysioNet 2019 features):
      1. Shock_Index (HR / SBP) — Berger et al. (2013), Shock
      2. Mod_Shock_Index (HR / MAP) — Liu et al. (2012), Emerg Med J
      3. Pulse_Pressure (SBP - DBP) — Marik et al. (2011), Crit Care Med
      4. BUN_Creat_Ratio (BUN / Creatinine) — Uchino et al. (2005), JAMA
      5. SIRS_Score (0-4 systemic inflammatory criteria) — Bone et al. (1992), Chest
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
