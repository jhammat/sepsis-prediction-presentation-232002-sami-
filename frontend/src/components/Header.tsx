"use client";

import React from "react";

interface HeaderProps {
  apiOnline: boolean;
  apiRuntime: string;
}

// =========================================================================
// CODE FOR THE TOP HEADER & NAVIGATION BAR
// (If teacher asks to edit the brand name, badge, or nav menu, edit here!)
// =========================================================================
export default function Header({ apiOnline, apiRuntime }: HeaderProps) {
  return (
    <header className="sticky top-0 z-50 bg-white/90 backdrop-blur-md border-b border-slate-200">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        {/* Brand logo and project title */}
        <a href="#top" className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-rose-600 to-indigo-700 flex items-center justify-center text-white font-bold shadow-sm">
            S
          </div>
          <div>
            <span className="text-lg font-extrabold tracking-tight text-slate-900">
              Sepsis<span className="text-rose-600">Lab 2026</span>
            </span>
            <p className="text-[11px] text-slate-500 leading-none">
              Conformal Early Sepsis Triage · BSSE 7B (232002)
            </p>
          </div>
        </a>

        {/* Navigation links to jump smoothly to each section */}
        <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
          <a href="#triage" className="hover:text-rose-600 transition-colors">
            Live Triage
          </a>
          <a href="#benchmarks" className="hover:text-rose-600 transition-colors">
            Hospital A→B
          </a>
          <a href="#cohort" className="hover:text-rose-600 transition-colors">
            Emory Cohort
          </a>
          <a href="#literature" className="hover:text-rose-600 transition-colors">
            Figures &amp; Literature
          </a>
        </nav>

        {/* Live status badge showing PHP Backend + Python ML connection */}
        <div className="flex items-center gap-3">
          <div
            className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold border ${
              apiOnline
                ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                : "bg-amber-50 text-amber-700 border-amber-200"
            }`}
          >
            <span
              className={`w-2 h-2 rounded-full ${
                apiOnline ? "bg-emerald-500 animate-pulse" : "bg-amber-500"
              }`}
            />
            <span>{apiOnline ? `${apiRuntime} Live` : "Connecting API..."}</span>
          </div>
        </div>
      </div>
    </header>
  );
}
