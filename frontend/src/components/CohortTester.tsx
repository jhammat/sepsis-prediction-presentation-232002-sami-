"use client";

import React, { useEffect, useState } from "react";
import { BatchResponse, runBatchPrediction } from "@/lib/api";

interface CohortTesterProps {
  onSelectPatient: (features: Record<string, number>) => void;
}

// =========================================================================
// CODE FOR THE UNTOUCHED EMORY HOSPITAL B 20-PATIENT COHORT TESTER
// (Clicking "Inspect" loads that real patient straight into the live calculator!)
// =========================================================================
export default function CohortTester({ onSelectPatient }: CohortTesterProps) {
  const [batch, setBatch] = useState<BatchResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);

  const loadBatch = async () => {
    setLoading(true);
    try {
      const res = await runBatchPrediction(0.1);
      setBatch(res);
    } catch {
      // Handled silently if backend is still starting
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadBatch();
  }, []);

  return (
    <section id="cohort" className="py-16 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 mb-6">
        <div>
          <span className="text-xs font-bold uppercase tracking-wider text-emerald-700">
            Real External Dataset Sample (data/hospital_b_emory_sample.csv)
          </span>
          <h2 className="text-2xl sm:text-3xl font-extrabold text-slate-900 mt-1">
            Hospital B (Emory University) Batch Triage Audit
          </h2>
          <p className="text-sm text-slate-600 mt-1">
            20 untouched ICU records scored live through <code>POST /api/predict-batch</code> on
            our PHP 8.3 REST API. Click any row to inspect it in the bedside monitor above.
          </p>
        </div>

        <button
          type="button"
          onClick={loadBatch}
          className="px-4 py-2.5 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-xs font-bold shadow-sm transition cursor-pointer"
        >
          {loading ? "Evaluating..." : "Re-Run Batch Audit"}
        </button>
      </div>

      {/* Quick Cohort Summary Bar */}
      {batch && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-5">
          <div className="bg-white rounded-xl border border-slate-200 p-4">
            <div className="text-xs text-slate-500">Ensemble Accuracy</div>
            <div className="text-2xl font-mono font-extrabold text-slate-900">
              {batch.ens_accuracy}%
            </div>
          </div>
          <div className="bg-emerald-50 rounded-xl border border-emerald-200 p-4">
            <div className="text-xs text-emerald-700">Cleared {"{0}"}</div>
            <div className="text-2xl font-mono font-extrabold text-emerald-800">
              {batch.triage_counts.CLEARED || 0}
            </div>
          </div>
          <div className="bg-amber-50 rounded-xl border border-amber-200 p-4">
            <div className="text-xs text-amber-700">Indeterminate {"{0,1}"}</div>
            <div className="text-2xl font-mono font-extrabold text-amber-800">
              {batch.triage_counts.INDETERMINATE || 0}
            </div>
          </div>
          <div className="bg-rose-50 rounded-xl border border-rose-200 p-4">
            <div className="text-xs text-rose-700">Sepsis Alert {"{1}"}</div>
            <div className="text-2xl font-mono font-extrabold text-rose-800">
              {batch.triage_counts.SEPSIS_ALERT || 0}
            </div>
          </div>
        </div>
      )}

      {/* Patient Cohort Table */}
      <div className="overflow-x-auto bg-white rounded-2xl border border-slate-200 shadow-sm">
        <table className="min-w-full text-left text-xs">
          <thead className="bg-slate-50 text-slate-700 border-b border-slate-200">
            <tr>
              <th className="px-4 py-3 font-bold">Patient ID</th>
              <th className="px-4 py-3 font-bold">Actual Label</th>
              <th className="px-4 py-3 font-bold text-center">HR / SBP</th>
              <th className="px-4 py-3 font-bold text-center">Temp / Lactate</th>
              <th className="px-4 py-3 font-bold text-center">SIRS / Shock</th>
              <th className="px-4 py-3 font-bold text-center">Ensemble Prob</th>
              <th className="px-4 py-3 font-bold">Conformal Zone</th>
              <th className="px-4 py-3 font-bold text-right">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {(batch?.rows || []).map((row) => (
              <tr key={row.id} className="hover:bg-slate-50">
                <td className="px-4 py-2.5 font-mono font-bold text-slate-900">{row.id}</td>
                <td className="px-4 py-2.5">
                  <span
                    className={`px-2 py-0.5 rounded font-semibold ${
                      row.actual_label === 1
                        ? "bg-rose-100 text-rose-700"
                        : "bg-slate-100 text-slate-700"
                    }`}
                  >
                    {row.actual_text}
                  </span>
                </td>
                <td className="px-4 py-2.5 text-center font-mono">
                  {row.HR} / {row.SBP}
                </td>
                <td className="px-4 py-2.5 text-center font-mono">
                  {row.Temp}°C / {row.Lactate}
                </td>
                <td className="px-4 py-2.5 text-center font-mono">
                  {row.SIRS_Score}/4 · {row.Shock_Index}
                </td>
                <td className="px-4 py-2.5 text-center font-mono font-bold">
                  {row.ens_prob.toFixed(2)}%
                </td>
                <td className="px-4 py-2.5 font-semibold">{row.conformal_label}</td>
                <td className="px-4 py-2.5 text-right">
                  <button
                    type="button"
                    onClick={() => {
                      onSelectPatient(row.features);
                      document.getElementById("triage")?.scrollIntoView({ behavior: "smooth" });
                    }}
                    className="px-3 py-1 rounded-lg bg-indigo-50 hover:bg-indigo-100 text-indigo-700 font-bold cursor-pointer"
                  >
                    Inspect
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
