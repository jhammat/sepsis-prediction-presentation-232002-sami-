"use client";

import React from "react";

// =========================================================================
// CODE FOR THE PAGE FOOTER (Student info, architecture stack & GitHub link)
// =========================================================================
export default function Footer() {
  return (
    <footer className="bg-slate-950 text-slate-400 py-10 border-t border-slate-800">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs">
        <div>
          <strong className="text-white">SepsisLab 2026</strong> · Muhammad Sami (232002) · BSSE
          7B · Air University, Islamabad
        </div>
        <div className="flex flex-wrap items-center gap-4">
          <span>Stack: Next.js + PHP 8.3 API + Python ML + Docker + AWS EC2 + Ansible</span>
          <a
            href="https://github.com/jhammat/sepsis-prediction-presentation-232002-sami-"
            target="_blank"
            rel="noreferrer"
            className="text-rose-400 hover:text-rose-300 font-semibold"
          >
            GitHub Repository →
          </a>
        </div>
      </div>
    </footer>
  );
}
