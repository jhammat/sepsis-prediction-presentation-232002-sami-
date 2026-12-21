"use client";

import React from "react";

// =========================================================================
// CODE FOR THE HERO BANNER SECTION (Main heading, summary, and 4 stat cards)
// (Super easy to tweak headline text, button labels, or colors during viva!)
// =========================================================================
export default function HeroSection() {
  // Top 4 research numbers displayed right below the hero buttons
  const keyMetrics = [
    {
      value: "0.8043",
      label: "External Hospital B AUROC",
      note: "+6.03% over biased EHR baseline",
      accent: "text-indigo-700",
    },
    {
      value: "95.13%",
      label: "Split Conformal Coverage",
      note: "Verified on 20,000 Emory patients",
      accent: "text-emerald-700",
    },
    {
      value: "-93.2%",
      label: "Hard False Alarm Reduction",
      note: "3-state triage abstains on uncertainty",
      accent: "text-rose-600",
    },
    {
      value: "0.3131",
      label: "Official PhysioNet Utility",
      note: "+19.4% relative gain · Zero Test SMOTE",
      accent: "text-amber-700",
    },
  ];

  return (
    <section
      id="top"
      className="relative overflow-hidden bg-gradient-to-b from-slate-950 via-slate-900 to-slate-900 text-white py-16 lg:py-20"
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Research & Stack Eyebrow Pill */}
        <div className="inline-flex flex-wrap items-center gap-2 px-3.5 py-1.5 rounded-full bg-white/10 border border-white/15 text-xs font-medium text-slate-200 mb-6">
          <span className="w-2 h-2 rounded-full bg-rose-500" />
          <span>IEEE Access 2026 Research &amp; DevOps Capstone</span>
          <span className="text-slate-500">|</span>
          <span className="text-emerald-300">
            Next.js UI → PHP 8.3 REST API → Python Conformal ML
          </span>
        </div>

        {/* Main Hero Title */}
        <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight leading-tight max-w-4xl">
          Conformalized Domain-Debiased{" "}
          <span className="text-transparent bg-clip-text bg-gradient-to-r from-rose-400 to-indigo-400">
            Early Sepsis Triage
          </span>{" "}
          Across Hospitals
        </h1>

        {/* Plain-English Explanation of the Research */}
        <p className="mt-5 text-base sm:text-lg text-slate-300 max-w-3xl leading-relaxed">
          Trained strictly on <strong>Hospital A (Beth Israel Deaconess, n=20,336)</strong> and
          externally tested on untouched <strong>Hospital B (Emory University, n=20,000)</strong>{" "}
          across <strong>1,552,210 ICU patient-hours</strong>. By stripping hospital-specific lab
          ordering shortcuts and wrapping our calibrated ensemble in{" "}
          <strong>Mondrian Split Conformal Prediction</strong>, we eliminate cross-hospital collapse
          and cut ICU alarm fatigue by 93.2%.
        </p>

        {/* Action Buttons */}
        <div className="mt-8 flex flex-wrap gap-4">
          <a
            href="#triage"
            className="px-6 py-3 rounded-xl bg-rose-600 hover:bg-rose-500 text-white font-semibold text-sm shadow-lg shadow-rose-600/20 transition"
          >
            Try Live Conformal Triage →
          </a>
          <a
            href="#benchmarks"
            className="px-6 py-3 rounded-xl bg-white/10 hover:bg-white/15 border border-white/20 text-white font-semibold text-sm transition"
          >
            Inspect Hospital A→B Proof
          </a>
        </div>

        {/* 4 Highlight Stat Cards */}
        <div className="mt-12 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {keyMetrics.map((m) => (
            <div
              key={m.label}
              className="rounded-2xl bg-white text-slate-900 p-5 shadow-md border border-slate-100"
            >
              <div className={`text-3xl font-extrabold tracking-tight ${m.accent}`}>
                {m.value}
              </div>
              <div className="mt-1 text-sm font-bold text-slate-800">{m.label}</div>
              <div className="mt-1 text-xs text-slate-500">{m.note}</div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
