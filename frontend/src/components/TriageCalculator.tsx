"use client";

import React, { useState, useEffect, useCallback } from "react";
import { ClinicalField, PredictResponse, runPrediction } from "@/lib/api";

interface TriageCalculatorProps {
  schema: ClinicalField[];
  externalPatient?: Record<string, number> | null;
}

// =========================================================================
// CLINICAL PRESETS — Click any preset button to demonstrate all 3 triage states
// =========================================================================
const CLINICAL_PRESETS: Record<
  string,
  { name: string; tag: string; values: Record<string, number> }
> = {
  cleared: {
    name: "Stable ICU Recovery",
    tag: "Cleared {0}",
    values: {
      HR: 72, O2Sat: 99, Temp: 36.8, SBP: 124, MAP: 84, DBP: 72, Resp: 14,
      Lactate: 1.0, WBC: 7.2, Creatinine: 0.8, BUN: 13, Platelets: 240,
      Bilirubin_total: 0.6, FiO2: 0.21, pH: 7.4, PaCO2: 39, Glucose: 104,
      ICULOS: 10, Age: 54,
    },
  },
  indeterminate: {
    name: "Borderline / Uncertain",
    tag: "Indeterminate {0,1}",
    values: {
      HR: 98, O2Sat: 95, Temp: 38.1, SBP: 104, MAP: 72, DBP: 60, Resp: 21,
      Lactate: 2.1, WBC: 13.2, Creatinine: 1.3, BUN: 22, Platelets: 165,
      Bilirubin_total: 1.2, FiO2: 0.4, pH: 7.35, PaCO2: 34, Glucose: 152,
      ICULOS: 28, Age: 64,
    },
  },
  alert: {
    name: "Septic Shock & Organ Stress",
    tag: "Sepsis Alert {1}",
    values: {
      HR: 130, O2Sat: 88, Temp: 39.3, SBP: 80, MAP: 52, DBP: 42, Resp: 30,
      Lactate: 5.8, WBC: 22.5, Creatinine: 3.1, BUN: 52, Platelets: 78,
      Bilirubin_total: 3.2, FiO2: 0.85, pH: 7.23, PaCO2: 27, Glucose: 220,
      ICULOS: 72, Age: 72,
    },
  },
};

// =========================================================================
// CODE FOR THE LIVE CONFORMAL TRIAGE CALCULATOR
// (Vitals inputs on the left, live PHP -> Python ML Conformal Result on right)
// =========================================================================
export default function TriageCalculator({
  schema,
  externalPatient,
}: TriageCalculatorProps) {
  const [features, setFeatures] = useState<Record<string, number>>(
    CLINICAL_PRESETS.indeterminate.values
  );
  const [alpha, setAlpha] = useState<number>(0.1);
  const [activeTab, setActiveTab] = useState<string>("vitals");
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // When a patient row is clicked in the Emory Cohort table, load their vitals here
  useEffect(() => {
    if (externalPatient) {
      setFeatures((prev) => ({ ...prev, ...externalPatient }));
    }
  }, [externalPatient]);

  // Call the PHP REST API -> Python ML engine whenever inputs or alpha change
  const evaluatePatient = useCallback(
    async (vals: Record<string, number>, currentAlpha: number) => {
      setLoading(true);
      setError(null);
      try {
        const res = await runPrediction(vals, currentAlpha);
        setResult(res);
      } catch (e) {
        setError(e instanceof Error ? e.message : "Could not reach PHP API");
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    const timer = setTimeout(() => {
      evaluatePatient(features, alpha);
    }, 220);
    return () => clearTimeout(timer);
  }, [features, alpha, evaluatePatient]);

  const handleFieldChange = (key: string, val: number) => {
    setFeatures((prev) => ({ ...prev, [key]: val }));
  };

  // Filter fields for the active clinical category tab
  const visibleFields = schema.filter(
    (f) => f.category === activeTab && !f.excluded_debiased
  );

  const triage = result?.conformal_triage;
  const triageStyle =
    triage?.code === "SEPSIS_ALERT"
      ? "bg-rose-50 border-rose-300 text-rose-900"
      : triage?.code === "INDETERMINATE"
      ? "bg-amber-50 border-amber-300 text-amber-900"
      : "bg-emerald-50 border-emerald-300 text-emerald-900";

  const badgeStyle =
    triage?.code === "SEPSIS_ALERT"
      ? "bg-rose-600 text-white"
      : triage?.code === "INDETERMINATE"
      ? "bg-amber-500 text-white"
      : "bg-emerald-600 text-white";

  return (
    <section id="triage" className="py-16 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
      {/* Section Heading */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-8">
        <div>
          <span className="text-xs font-bold uppercase tracking-wider text-rose-600">
            Interactive Clinical Sandbox
          </span>
          <h2 className="text-2xl sm:text-3xl font-extrabold text-slate-900 mt-1">
            Live 3-State Split Conformal Triage Monitor
          </h2>
          <p className="text-sm text-slate-600 mt-1">
            Every slider sends a real REST JSON request to our <strong>PHP 8.3 API</strong>,
            which validates inputs and runs the <strong>Python Debiased Ensemble + TreeSHAP</strong>.
          </p>
        </div>

        {/* Conformal Alpha selector (90% vs 95% coverage guarantee) */}
        <div className="flex items-center gap-2 bg-white p-1.5 rounded-xl border border-slate-200 shadow-sm">
          <span className="text-xs font-semibold text-slate-500 px-2">
            Conformal Guarantee:
          </span>
          <button
            type="button"
            onClick={() => setAlpha(0.1)}
            className={`px-3 py-1.5 rounded-lg text-xs font-bold transition ${
              alpha === 0.1
                ? "bg-slate-900 text-white"
                : "text-slate-600 hover:bg-slate-100"
            }`}
          >
            90% (α=0.10)
          </button>
          <button
            type="button"
            onClick={() => setAlpha(0.05)}
            className={`px-3 py-1.5 rounded-lg text-xs font-bold transition ${
              alpha === 0.05
                ? "bg-slate-900 text-white"
                : "text-slate-600 hover:bg-slate-100"
            }`}
          >
            95% (α=0.05)
          </button>
        </div>
      </div>

      {/* Quick Patient Presets Row */}
      <div className="flex flex-wrap items-center gap-3 mb-6">
        <span className="text-xs font-bold text-slate-500 uppercase">
          Demo Presets:
        </span>
        {Object.entries(CLINICAL_PRESETS).map(([key, preset]) => (
          <button
            key={key}
            type="button"
            onClick={() => setFeatures((prev) => ({ ...prev, ...preset.values }))}
            className="px-4 py-2 rounded-xl bg-white hover:bg-slate-50 border border-slate-200 text-xs font-semibold text-slate-800 shadow-sm transition flex items-center gap-2 cursor-pointer"
          >
            <span>{preset.name}</span>
            <span className="px-2 py-0.5 rounded-md bg-slate-100 text-slate-600 text-[11px]">
              {preset.tag}
            </span>
          </button>
        ))}
      </div>

      {/* Two-Column Workspace: Left = Patient Inputs, Right = Conformal Triage Output */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* LEFT COLUMN: Vital signs & Lab sliders */}
        <div className="lg:col-span-7 bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
          {/* Category Tabs */}
          <div className="flex flex-wrap gap-2 border-b border-slate-100 pb-4 mb-5">
            {[
              { id: "vitals", label: "Vital Signs (7)" },
              { id: "labs_primary", label: "Key Sepsis Labs (10)" },
              { id: "labs_extended", label: "Extended Labs (13)" },
              { id: "demographics", label: "ICU Timeline & Age" },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`px-3.5 py-2 rounded-xl text-xs font-bold transition cursor-pointer ${
                  activeTab === tab.id
                    ? "bg-slate-900 text-white"
                    : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {/* Feature Sliders Grid */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 max-h-[520px] overflow-y-auto pr-1">
            {visibleFields.map((field) => {
              const currentVal =
                features[field.key] !== undefined ? features[field.key] : field.default;
              return (
                <div
                  key={field.key}
                  className="p-3.5 rounded-xl bg-slate-50 border border-slate-200/80"
                >
                  <div className="flex justify-between items-baseline mb-1">
                    <label
                      htmlFor={`input-${field.key}`}
                      className="text-xs font-bold text-slate-800"
                    >
                      {field.label}
                    </label>
                    <span className="text-sm font-mono font-bold text-indigo-700">
                      {currentVal} <span className="text-[11px] text-slate-500">{field.unit}</span>
                    </span>
                  </div>
                  <input
                    id={`input-${field.key}`}
                    type="range"
                    min={field.min}
                    max={field.max}
                    step={field.step}
                    value={currentVal}
                    onChange={(e) =>
                      handleFieldChange(field.key, parseFloat(e.target.value))
                    }
                    className="w-full accent-rose-600 cursor-pointer"
                  />
                  <div className="flex justify-between text-[11px] text-slate-500 mt-1">
                    <span>Normal: {field.normal}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* RIGHT COLUMN: Split Conformal Result + Coupled Ratios + TreeSHAP */}
        <div className="lg:col-span-5 flex flex-col gap-5">
          {error && (
            <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-sm">
              {error}
            </div>
          )}

          {/* Main Conformal Triage Decision Card */}
          <div className={`rounded-2xl border-2 p-6 shadow-sm transition ${triageStyle}`}>
            <div className="flex items-center justify-between gap-2 mb-3">
              <span className={`px-3 py-1 rounded-full text-xs font-extrabold ${badgeStyle}`}>
                {loading ? "Scoring..." : triage?.label || "Loading..."}
              </span>
              <span className="text-xs font-mono font-semibold opacity-80">
                Set {triage?.set || "..."}
              </span>
            </div>

            <div className="flex items-baseline gap-3 mt-2">
              <span className="text-4xl font-extrabold font-mono">
                {triage ? `${triage.ensemble_probability_pct.toFixed(2)}%` : "--"}
              </span>
              <span className="text-xs font-medium opacity-80">
                Calibrated Consensus Probability
              </span>
            </div>

            <p className="mt-3 text-sm leading-relaxed font-medium">
              {triage?.action || "Waiting for PHP API response..."}
            </p>

            {triage && (
              <div className="mt-4 pt-3 border-t border-black/10 grid grid-cols-2 gap-2 text-xs">
                <div>
                  <span className="opacity-70">Conformal Cutoffs:</span>{" "}
                  <strong>
                    {(triage.t_low * 100).toFixed(2)}% – {(triage.t_high * 100).toFixed(2)}%
                  </strong>
                </div>
                <div>
                  <span className="opacity-70">Served via:</span>{" "}
                  <strong>{result?.api_gateway?.served_by || "PHP 8.3 API"}</strong>
                </div>
              </div>
            )}
          </div>

          {/* 3-Model Breakdown (XGBoost, LightGBM, Random Forest) */}
          {result && (
            <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-3">
                Debiased Model Consensus (39 Universal Features)
              </h3>
              <div className="grid grid-cols-3 gap-2.5">
                {["XGBoost", "LightGBM", "Random Forest"].map((m) => {
                  const p = result.predictions[m];
                  if (!p) return null;
                  return (
                    <div
                      key={m}
                      className="p-3 rounded-xl bg-slate-50 border border-slate-200 text-center"
                    >
                      <div className="text-[11px] font-bold text-slate-600">{m}</div>
                      <div className="text-lg font-mono font-extrabold text-slate-900 mt-1">
                        {p.probability_pct.toFixed(2)}%
                      </div>
                      <div className="text-[10px] font-semibold text-slate-500">
                        {p.risk_tier}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Coupled Sepsis-3 / SIRS Clinical Ratios Card */}
          {result?.clinical_indices && (
            <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-3">
                Novelty Ratios (Coupled Sepsis-3 &amp; SIRS)
              </h3>
              <div className="grid grid-cols-2 gap-2.5 text-xs">
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                  <div className="text-slate-500">Shock Index (HR/SBP)</div>
                  <div className="font-mono font-bold text-slate-900 text-sm">
                    {result.clinical_indices.Shock_Index}
                  </div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                  <div className="text-slate-500">Mod. Shock (HR/MAP)</div>
                  <div className="font-mono font-bold text-slate-900 text-sm">
                    {result.clinical_indices.Mod_Shock_Index}
                  </div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                  <div className="text-slate-500">SIRS Score</div>
                  <div className="font-mono font-bold text-slate-900 text-sm">
                    {result.clinical_indices.SIRS_Score} / 4
                  </div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                  <div className="text-slate-500">qSOFA Proxy</div>
                  <div className="font-mono font-bold text-slate-900 text-sm">
                    {result.clinical_indices.qSOFA_Proxy} / 2
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Live Patient-Level TreeSHAP Drivers */}
          {result?.top_drivers && (
            <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-3">
                Live TreeSHAP Top Risk Drivers
              </h3>
              <div className="space-y-2">
                {result.top_drivers.slice(0, 5).map((d) => {
                  const increases = d.shap_value > 0;
                  return (
                    <div
                      key={d.key}
                      className="flex items-center justify-between text-xs py-1.5 border-b border-slate-100 last:border-0"
                    >
                      <div>
                        <span className="font-bold text-slate-800">{d.label}</span>
                        <span className="text-slate-500 ml-1.5">
                          ({d.value} {d.unit})
                        </span>
                      </div>
                      <span
                        className={`font-mono font-bold px-2 py-0.5 rounded ${
                          increases
                            ? "bg-rose-50 text-rose-700"
                            : "bg-emerald-50 text-emerald-700"
                        }`}
                      >
                        {increases ? "+" : ""}
                        {d.shap_value.toFixed(3)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
