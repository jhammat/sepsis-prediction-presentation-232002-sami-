"use client";

import React from "react";
import { MetadataResponse } from "@/lib/api";

interface LiteratureSectionProps {
  metadata: MetadataResponse | null;
}

// =========================================================================
// CODE FOR RESEARCH FIGURES GALLERY & 2025-2026 PEER-REVIEWED LITERATURE
// (Shows all 5 300-DPI IEEE publication plots + journal citations)
// =========================================================================
const RESEARCH_FIGURES = [
  {
    src: "/figures/fig1_ehr_workflow_shift.png",
    title: "Fig 1. Hospital A vs Hospital B Lab-Ordering Shift Proof",
  },
  {
    src: "/figures/fig2_cross_hospital_ablation.png",
    title: "Fig 2. Biased vs Debiased Cross-Hospital Ablation",
  },
  {
    src: "/figures/fig3_conformal_triage_zones.png",
    title: "Fig 3. Split Conformal 3-State Triage & False Alarm Reduction",
  },
  {
    src: "/figures/fig4_roc_pr_calibration_dca.png",
    title: "Fig 4. ROC, PR, Calibration & Decision Curve Analysis",
  },
  {
    src: "/figures/fig5_shap_global_and_local.png",
    title: "Fig 5. Global & Local TreeSHAP Explainability on Hospital B",
  },
];

export default function LiteratureSection({ metadata }: LiteratureSectionProps) {
  const papers = metadata?.literature_review || [];

  return (
    <section
      id="literature"
      className="py-16 bg-slate-50 border-t border-slate-200"
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <span className="text-xs font-bold uppercase tracking-wider text-rose-600">
          Publication Assets &amp; Peer-Reviewed Foundation
        </span>
        <h2 className="text-2xl sm:text-3xl font-extrabold text-slate-900 mt-1">
          300-DPI IEEE Paper Figures &amp; 2025–2026 Literature
        </h2>

        {/* Publication Figures Grid */}
        <div className="mt-8 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {RESEARCH_FIGURES.map((fig) => (
            <div
              key={fig.src}
              className="bg-white rounded-2xl border border-slate-200 overflow-hidden shadow-sm"
            >
              <img
                src={fig.src}
                alt={fig.title}
                className="w-full h-52 object-contain bg-white p-2"
              />
              <div className="px-4 py-3 border-t border-slate-100 text-xs font-bold text-slate-800">
                {fig.title}
              </div>
            </div>
          ))}
        </div>

        {/* Peer-Reviewed Citations List */}
        <h3 className="text-lg font-extrabold text-slate-900 mt-12 mb-4">
          Key Base Papers &amp; Clinical Literature ({papers.length} Citations)
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {papers.map((p) => (
            <div
              key={p.id}
              className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm"
            >
              <div className="flex items-center justify-between gap-2 mb-1">
                <span className="px-2 py-0.5 rounded bg-indigo-50 text-indigo-700 text-[11px] font-bold">
                  [{p.id}] {p.role}
                </span>
                <span className="text-xs font-mono text-slate-500">{p.year}</span>
              </div>
              <h4 className="text-sm font-bold text-slate-900 mt-1">{p.title}</h4>
              <p className="text-xs text-slate-600 mt-1">
                {p.authors} · <em>{p.venue}</em>
              </p>
              <p className="text-xs text-slate-700 mt-2 leading-relaxed">{p.finding}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
