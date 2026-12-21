"use client";

import React from "react";
import { MetadataResponse } from "@/lib/api";

interface ResearchBenchmarksProps {
  metadata: MetadataResponse | null;
}

// =========================================================================
// CODE FOR HOSPITAL A -> B BENCHMARKS, ABLATION & CONFORMAL COVERAGE TABLES
// (Displays exact verified results from data/ablation_2026_results.csv)
// =========================================================================
export default function ResearchBenchmarks({ metadata }: ResearchBenchmarksProps) {
  const ablationRows = metadata?.ablation_2026 || [];
  const conformalRows = metadata?.conformal_triage_results || [];

  return (
    <section
      id="benchmarks"
      className="py-16 bg-white border-y border-slate-200"
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <span className="text-xs font-bold uppercase tracking-wider text-indigo-600">
          Empirical Proof · Zero Test-Set SMOTE · Zero Patient Overlap
        </span>
        <h2 className="text-2xl sm:text-3xl font-extrabold text-slate-900 mt-1">
          Hospital A (BIDMC) → Hospital B (Emory) External Validation
        </h2>
        <p className="text-sm text-slate-600 mt-2 max-w-3xl">
          Hospital-specific lab-ordering flags (<code>DBP_measured +34.18 pp</code>,{" "}
          <code>FiO2_measured -11.93 pp</code>) cause standard models to collapse by{" "}
          <strong>-6.93% AUROC</strong> on an unseen hospital. Our domain-debiased 39-feature
          ensemble completely eliminates this collapse.
        </p>

        {/* Table 1: Cross-Hospital Debiasing Ablation */}
        <div className="mt-8 overflow-x-auto rounded-2xl border border-slate-200 shadow-sm">
          <table className="min-w-full text-left text-xs sm:text-sm">
            <thead className="bg-slate-900 text-white">
              <tr>
                <th className="px-4 py-3 font-semibold">Pipeline &amp; Model</th>
                <th className="px-4 py-3 font-semibold text-center">Features</th>
                <th className="px-4 py-3 font-semibold text-center">Hosp A Cal AUROC</th>
                <th className="px-4 py-3 font-semibold text-center">Hosp B Ext AUROC</th>
                <th className="px-4 py-3 font-semibold text-center">Hosp B AUPRC</th>
                <th className="px-4 py-3 font-semibold text-center">PhysioNet Utility</th>
                <th className="px-4 py-3 font-semibold text-center">Brier Score</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {ablationRows.map((row, idx) => {
                const isWinner = String(row.Model || "").includes("Ensemble");
                return (
                  <tr
                    key={idx}
                    className={
                      isWinner
                        ? "bg-emerald-50/70 font-semibold text-slate-900"
                        : "hover:bg-slate-50 text-slate-700"
                    }
                  >
                    <td className="px-4 py-3">
                      {String(row.Pipeline || "")} —{" "}
                      <span className="font-bold">{String(row.Model || "")}</span>
                    </td>
                    <td className="px-4 py-3 text-center font-mono">
                      {String(row.Features ?? "")}
                    </td>
                    <td className="px-4 py-3 text-center font-mono">
                      {Number(row.HospA_Cal_AUROC || 0).toFixed(4)}
                    </td>
                    <td className="px-4 py-3 text-center font-mono font-bold text-indigo-700">
                      {Number(row.HospB_AUROC || 0).toFixed(4)}
                    </td>
                    <td className="px-4 py-3 text-center font-mono">
                      {Number(row.HospB_AUPRC || 0).toFixed(4)}
                    </td>
                    <td className="px-4 py-3 text-center font-mono font-bold text-emerald-700">
                      {Number(row.HospB_Utility || 0).toFixed(4)}
                    </td>
                    <td className="px-4 py-3 text-center font-mono">
                      {Number(row.HospB_Brier || 0).toFixed(5)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Table 2: Mondrian Split Conformal Prediction Guarantees */}
        <h3 className="text-lg font-extrabold text-slate-900 mt-12 mb-3">
          Mondrian Split Conformal 3-State Triage Guarantees on Hospital B (761,995 Hours)
        </h3>
        <div className="overflow-x-auto rounded-2xl border border-slate-200 shadow-sm">
          <table className="min-w-full text-left text-xs sm:text-sm">
            <thead className="bg-slate-100 text-slate-800 border-b border-slate-200">
              <tr>
                <th className="px-4 py-3 font-bold">Model</th>
                <th className="px-4 py-3 font-bold text-center">α</th>
                <th className="px-4 py-3 font-bold text-center">Empirical Coverage</th>
                <th className="px-4 py-3 font-bold text-center">Cleared {"{0}"}</th>
                <th className="px-4 py-3 font-bold text-center">Indeterminate {"{0,1}"}</th>
                <th className="px-4 py-3 font-bold text-center">Sepsis Alert {"{1}"}</th>
                <th className="px-4 py-3 font-bold text-center">False Alarm Reduction</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {conformalRows.slice(0, 6).map((row, idx) => (
                <tr key={idx} className="hover:bg-slate-50 text-slate-700">
                  <td className="px-4 py-3 font-semibold">{String(row.Model || "")}</td>
                  <td className="px-4 py-3 text-center font-mono">{String(row.alpha)}</td>
                  <td className="px-4 py-3 text-center font-mono font-bold text-emerald-700">
                    {(Number(row.empirical_coverage || 0) * 100).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 text-center font-mono">
                    {Number(row.pct_cleared || 0).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 text-center font-mono text-amber-700">
                    {Number(row.pct_indeterminate || 0).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 text-center font-mono text-rose-700">
                    {Number(row.pct_alert || 0).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 text-center font-mono font-bold text-rose-600">
                    -{Number(row.false_alarm_reduction_vs_matched_pct || 0).toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
