/**
 * api.ts — Helper that connects our Next.js frontend to the PHP 8.3 REST API.
 *
 * Notice how it automatically detects the host (localhost or AWS EC2 public IP)
 * so you never have to hardcode your EC2 IP address when deploying!
 */

export function getApiBaseUrl(): string {
  // If NEXT_PUBLIC_API_URL is explicitly set in .env, use that
  if (process.env.NEXT_PUBLIC_API_URL) {
    return process.env.NEXT_PUBLIC_API_URL.replace(/\/$/, "");
  }
  // In the browser, talk to the PHP REST API running on port 8000 of the same host
  if (typeof window !== "undefined") {
    return `${window.location.protocol}//${window.location.hostname}:8000`;
  }
  return "http://localhost:8000";
}

export interface ClinicalField {
  key: string;
  label: string;
  unit: string;
  category: string;
  min: number;
  max: number;
  step: number;
  normal: string;
  desc: string;
  default: number;
  excluded_debiased?: boolean;
}

export interface MetadataResponse {
  version: string;
  dataset: string;
  base_paper: string;
  n_records_total: number;
  n_patients_total: number;
  n_records_hosp_a_train: number;
  n_patients_hosp_a_train: number;
  n_records_hosp_a_cal: number;
  n_patients_hosp_a_cal: number;
  n_records_hosp_b_test: number;
  n_patients_hosp_b_test: number;
  n_features: number;
  default_utility_threshold: number;
  best_model: string;
  pipeline_audit: Record<string, unknown>;
  schema: ClinicalField[];
  ablation_2026: Array<Record<string, string | number>>;
  conformal_triage_results: Array<Record<string, string | number>>;
  ehr_workflow_shift: Array<Record<string, string | number>>;
  novelty_ablation: Array<Record<string, string | number>>;
  literature_review: Array<{
    id: string;
    authors: string;
    year: number;
    title: string;
    venue: string;
    doi: string;
    role: string;
    finding: string;
  }>;
  api_gateway?: {
    language: string;
    cors_enabled: boolean;
    architecture: string;
  };
}

export interface PredictResponse {
  predictions: Record<
    string,
    {
      model: string;
      prediction: number;
      label: string;
      probability: number;
      probability_pct: number;
      risk_tier: string;
      confidence: number;
      threshold_used: number;
      conformal_triage?: string;
    }
  >;
  conformal_triage: {
    set: string;
    code: "CLEARED" | "INDETERMINATE" | "SEPSIS_ALERT";
    label: string;
    action: string;
    color: string;
    alpha: number;
    target_coverage: number;
    empirical_coverage_hosp_b?: number;
    t_low: number;
    t_high: number;
    false_alarm_reduction_pct?: number;
    ensemble_probability: number;
    ensemble_probability_pct: number;
  };
  models_agree: boolean;
  clinical_indices: {
    Shock_Index: number;
    Shock_Status: string;
    Mod_Shock_Index: number;
    Mod_Shock_Status: string;
    Pulse_Pressure: number;
    Pulse_Pressure_Status: string;
    BUN_Creat_Ratio: number;
    BUN_Creat_Status: string;
    SIRS_Score: number;
    SIRS_Positive: boolean;
    qSOFA_Proxy: number;
    qSOFA_Positive: boolean;
  };
  top_drivers: Array<{
    key: string;
    label: string;
    value: number;
    baseline: number;
    unit: string;
    shap_value: number;
    direction: string;
    impact_score: number;
  }>;
  api_gateway?: {
    served_by: string;
    validated_in_php: boolean;
  };
}

export interface BatchResponse {
  total: number;
  alpha: number;
  threshold: number;
  xgb_accuracy: number;
  lgb_accuracy: number;
  rf_accuracy: number;
  ens_accuracy: number;
  triage_counts: Record<string, number>;
  served_by?: string;
  rows: Array<{
    id: string;
    hospital: string;
    actual_label: number;
    actual_text: string;
    HR: number;
    SBP: number;
    Temp: number;
    Resp: number;
    WBC: number;
    Lactate: number;
    ICULOS: number;
    SIRS_Score: number;
    Shock_Index: number;
    ens_prob: number;
    conformal_code: string;
    conformal_label: string;
    conformal_set: string;
    features: Record<string, number>;
  }>;
}

export async function fetchHealth() {
  const res = await fetch(`${getApiBaseUrl()}/api/health`, { cache: "no-store" });
  if (!res.ok) throw new Error("PHP API health check failed");
  return res.json();
}

export async function fetchMetadata(): Promise<MetadataResponse> {
  const res = await fetch(`${getApiBaseUrl()}/api/metadata`, { cache: "no-store" });
  if (!res.ok) throw new Error("Failed to load research metadata from PHP API");
  return res.json();
}

export async function runPrediction(
  features: Record<string, number>,
  alpha: number
): Promise<PredictResponse> {
  const res = await fetch(`${getApiBaseUrl()}/api/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ features, alpha }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || "Prediction failed");
  }
  return res.json();
}

export async function runBatchPrediction(alpha: number): Promise<BatchResponse> {
  const res = await fetch(`${getApiBaseUrl()}/api/predict-batch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ alpha }),
  });
  if (!res.ok) throw new Error("Batch evaluation failed");
  return res.json();
}
