import os
import unittest
import joblib
import pandas as pd

from app import app, LITERATURE_REVIEW
from utils import calculate_risk_level, compute_sepsis_indices, conformal_triage_decision

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get(
    "DATA_DIR",
    os.path.join(BASE_DIR, "data")
    if os.path.isdir(os.path.join(BASE_DIR, "data"))
    else os.path.abspath(os.path.join(BASE_DIR, "..", "data")),
)


class TestSepsis2026DevOpsSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.bundle = joblib.load(os.path.join(BASE_DIR, "sepsis_prediction_model.pkl"))

    def test_01_risk_level_and_conformal_triage_utility(self):
        self.assertEqual(calculate_risk_level(0.15), "HIGH")
        self.assertEqual(calculate_risk_level(0.04), "MODERATE")
        self.assertEqual(calculate_risk_level(0.008), "LOW")
        with self.assertRaises(ValueError):
            calculate_risk_level(1.5)

        cleared = conformal_triage_decision(0.005, t_low=0.0107, t_high=0.0357)
        indet = conformal_triage_decision(0.020, t_low=0.0107, t_high=0.0357)
        alert = conformal_triage_decision(0.150, t_low=0.0107, t_high=0.0357)

        self.assertEqual(cleared["code"], "CLEARED")
        self.assertEqual(cleared["label"], "Cleared ({0})")
        self.assertEqual(indet["code"], "INDETERMINATE")
        self.assertEqual(indet["label"], "Indeterminate ({0, 1}) — Order Labs")
        self.assertEqual(alert["code"], "SEPSIS_ALERT")
        self.assertEqual(alert["label"], "Sepsis Alert ({1})")

    def test_02_coupled_sepsis_indices_utility(self):
        idx = compute_sepsis_indices({
            "HR": 120, "SBP": 80, "MAP": 55, "DBP": 45, "Temp": 39.1,
            "Resp": 26, "PaCO2": 29, "WBC": 18.5, "BUN": 44, "Creatinine": 2.0,
        })
        self.assertAlmostEqual(idx["Shock_Index"], 1.500, places=3)
        self.assertEqual(idx["SIRS_Score"], 4)
        self.assertEqual(idx["qSOFA_Proxy"], 2)
        self.assertEqual(idx["BUN_Creat_Ratio"], 22.0)

    def test_03_zero_leakage_and_no_test_smote_audit(self):
        audit = self.bundle.get("pipeline_audit", {})
        self.assertFalse(audit.get("test_set_smote_applied"))
        self.assertFalse(audit.get("calibration_set_smote_applied"))
        self.assertEqual(audit.get("patient_overlap_train_cal"), 0)
        self.assertEqual(audit.get("patient_overlap_train_test"), 0)
        self.assertEqual(audit.get("patient_overlap_cal_test"), 0)
        self.assertTrue(audit.get("ehr_lab_flags_excluded"))

        self.assertIn("XGBoost", self.bundle["models"])
        self.assertIn("LightGBM", self.bundle["models"])
        self.assertIn("Random Forest", self.bundle["models"])
        self.assertEqual(self.bundle["n_features"], 39)
        self.assertEqual(self.bundle["n_patients_hosp_b_test"], 20000)

    def test_04_cross_hospital_ablation_and_conformal_guarantees(self):
        ab_df = pd.read_csv(os.path.join(DATA_DIR, "ablation_2026_results.csv"))
        bia_xgb = ab_df[(ab_df["Pipeline"].str.contains("Biased Baseline")) & (ab_df["Model"] == "XGBoost")].iloc[0]
        deb_ens = ab_df[(ab_df["Pipeline"].str.contains("Debiased 2026")) & (ab_df["Model"].str.contains("Ensemble"))].iloc[0]

        self.assertGreater(float(deb_ens["HospB_AUROC"]), float(bia_xgb["HospB_AUROC"]) + 0.04)
        self.assertGreater(float(deb_ens["HospB_Utility"]), float(bia_xgb["HospB_Utility"]) + 0.03)
        self.assertLess(float(deb_ens["HospB_Brier"]), float(bia_xgb["HospB_Brier"]))

        cf_df = pd.read_csv(os.path.join(DATA_DIR, "conformal_triage_results.csv"))
        ens_05 = cf_df[(cf_df["Model"].str.contains("Ensemble")) & (cf_df["alpha"] == 0.05)].iloc[0]
        ens_10 = cf_df[(cf_df["Model"].str.contains("Ensemble")) & (cf_df["alpha"] == 0.10)].iloc[0]

        self.assertGreaterEqual(float(ens_05["empirical_coverage"]), 0.95)
        self.assertGreaterEqual(float(ens_10["empirical_coverage"]), 0.90)
        self.assertGreater(float(ens_05["false_alarm_reduction_vs_matched_pct"]), 80.0)
        self.assertGreater(float(ens_10["false_alarm_reduction_vs_matched_pct"]), 75.0)

    def test_05_literature_2025_2026_citations(self):
        self.assertGreaterEqual(len(LITERATURE_REVIEW), 10)
        years = [int(c["year"]) for c in LITERATURE_REVIEW]
        self.assertIn(2025, years)
        self.assertIn(2026, years)
        self.assertTrue(any("PMC12174992" in c["doi"] or "PMC12174992" in c["venue"] for c in LITERATURE_REVIEW))
        self.assertTrue(any("10.13026/v64v-d857" in c["doi"] for c in LITERATURE_REVIEW))

    def test_06_api_health_and_metadata_endpoints(self):
        h_res = self.client.get("/api/health")
        self.assertEqual(h_res.status_code, 200)
        self.assertEqual(h_res.get_json()["status"], "ok")

        res = self.client.get("/api/metadata")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(len(data["schema"]), 38)
        self.assertEqual(len(data["novelty_ablation"]), 4)
        self.assertGreaterEqual(len(data["conformal_triage_results"]), 8)
        self.assertEqual(len(data["sample_test_records"]), 20)
        self.assertFalse(data["pipeline_audit"]["test_set_smote_applied"])

    def test_07_api_predict_all_three_conformal_states(self):
        cases = {
            "CLEARED": {
                "HR": 72, "O2Sat": 99.0, "Temp": 36.8, "SBP": 124, "MAP": 84, "DBP": 72,
                "Resp": 14, "Lactate": 1.0, "WBC": 7.2, "Creatinine": 0.8, "BUN": 13,
                "Platelets": 240, "FiO2": 0.21, "ICULOS": 10,
            },
            "INDETERMINATE": {
                "HR": 98, "O2Sat": 95.0, "Temp": 38.1, "SBP": 104, "MAP": 72, "DBP": 60,
                "Resp": 21, "Lactate": 2.1, "WBC": 13.2, "Creatinine": 1.3, "BUN": 22,
                "Platelets": 165, "FiO2": 0.40, "ICULOS": 28,
            },
            "SEPSIS_ALERT": {
                "HR": 130, "O2Sat": 88.0, "Temp": 39.3, "SBP": 80, "MAP": 52, "DBP": 42,
                "Resp": 30, "Lactate": 5.8, "WBC": 22.5, "Creatinine": 3.1, "BUN": 52,
                "Platelets": 78, "FiO2": 0.85, "ICULOS": 72,
            },
        }
        for expected_code, feats in cases.items():
            res = self.client.post("/api/predict", json={"features": feats, "alpha": 0.10})
            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            self.assertEqual(body["conformal_triage"]["code"], expected_code)
            self.assertIn("XGBoost", body["predictions"])
            self.assertIn("LightGBM", body["predictions"])
            self.assertIn("Random Forest", body["predictions"])
            self.assertIn("Ensemble Consensus", body["predictions"])
            self.assertGreater(len(body["top_drivers"]), 0)
            self.assertIn("shap_value", body["top_drivers"][0])

    def test_08_api_predict_batch_hospital_b_cohort(self):
        res = self.client.post("/api/predict-batch", json={"alpha": 0.10})
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["total"], 20)
        self.assertGreaterEqual(data["ens_accuracy"], 85.0)
        self.assertIn("triage_counts", data)
        for row in data["rows"]:
            self.assertIn(row["conformal_code"], ("CLEARED", "INDETERMINATE", "SEPSIS_ALERT"))


if __name__ == "__main__":
    unittest.main()
