import os
import json
import unittest
import joblib
import pandas as pd

from app import app, NOVELTY_ABLATION, LITERATURE_REVIEW
from utils import calculate_risk_level, compute_sepsis_indices

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestSepsisDevOpsSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.bundle = joblib.load(os.path.join(BASE_DIR, "sepsis_prediction_model.pkl"))

    def test_01_risk_level_utility(self):
        self.assertEqual(calculate_risk_level(0.85), "HIGH")
        self.assertEqual(calculate_risk_level(0.35), "MODERATE")
        self.assertEqual(calculate_risk_level(0.15), "LOW")
        with self.assertRaises(ValueError):
            calculate_risk_level(1.5)

    def test_02_novelty_composite_indices_utility(self):
        idx = compute_sepsis_indices({
            "HR": 120, "SBP": 80, "MAP": 55, "DBP": 45, "Temp": 39.1,
            "Resp": 26, "PaCO2": 29, "WBC": 18.5, "BUN": 44, "Creatinine": 2.0
        })
        self.assertAlmostEqual(idx["Shock_Index"], 1.500, places=3)
        self.assertEqual(idx["SIRS_Score"], 4)
        self.assertEqual(idx["qSOFA_Proxy"], 2)
        self.assertEqual(idx["BUN_Creat_Ratio"], 22.0)

    def test_03_model_bundle_and_benchmark_bounds(self):
        self.assertIn("XGBoost", self.bundle["models"])
        self.assertIn("Random Forest", self.bundle["models"])
        self.assertEqual(self.bundle["n_features"], 77)
        self.assertGreaterEqual(self.bundle["n_records"], 100000)

        rc_df = pd.read_csv(os.path.join(BASE_DIR, "range_check.csv"))
        self.assertEqual(len(rc_df), 10)
        for _, row in rc_df.iterrows():
            val = float(row["Value"])
            self.assertGreaterEqual(val, 0.75, f"{row['Model']} {row['Metric']} below 0.75")
            self.assertLessEqual(val, 0.95, f"{row['Model']} {row['Metric']} above 0.95")

    def test_04_novelty_ablation_and_literature_citations(self):
        self.assertEqual(len(NOVELTY_ABLATION), 4)
        self.assertLess(NOVELTY_ABLATION[0]["ROC-AUC"], NOVELTY_ABLATION[-1]["ROC-AUC"])
        self.assertAlmostEqual(NOVELTY_ABLATION[-1]["ROC-AUC"], 0.9489, places=4)
        self.assertGreaterEqual(len(LITERATURE_REVIEW), 9)
        for cite in LITERATURE_REVIEW:
            self.assertTrue(cite["doi"].startswith("https://doi.org/"))

    def test_05_api_metadata_endpoint(self):
        res = self.client.get("/api/metadata")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(len(data["schema"]), 38)
        self.assertEqual(len(data["novelty_ablation"]), 4)
        self.assertGreaterEqual(len(data["literature_review"]), 9)
        self.assertEqual(len(data["sample_test_records"]), 20)

    def test_06_api_predict_healthy_vs_septic_shock(self):
        healthy_res = self.client.post("/api/predict", json={
            "features": {"HR": 74, "O2Sat": 98.5, "Temp": 36.8, "SBP": 122, "MAP": 84, "DBP": 72, "Resp": 15, "Lactate": 1.1, "WBC": 7.4, "Creatinine": 0.85, "BUN": 14, "ICULOS": 14},
            "ordered_labs_mode": "minimal",
            "threshold": 0.50
        }).get_json()
        shock_res = self.client.post("/api/predict", json={
            "features": {"HR": 128, "O2Sat": 89.0, "Temp": 39.2, "SBP": 82, "MAP": 52, "DBP": 44, "Resp": 30, "Lactate": 5.4, "WBC": 22.4, "Creatinine": 2.8, "BUN": 48, "ICULOS": 68},
            "ordered_labs_mode": "all",
            "threshold": 0.50
        }).get_json()

        self.assertEqual(healthy_res["predictions"]["XGBoost"]["prediction"], 0)
        self.assertEqual(shock_res["predictions"]["XGBoost"]["prediction"], 1)
        self.assertGreater(shock_res["predictions"]["XGBoost"]["probability"], 0.65)

    def test_07_api_batch_cohort_evaluation(self):
        res = self.client.post("/api/predict-batch", json={"threshold": 0.50})
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["total"], 20)
        self.assertGreaterEqual(data["xgb_accuracy"], 85.0)
        self.assertGreaterEqual(data["rf_accuracy"], 85.0)


if __name__ == "__main__":
    unittest.main()
