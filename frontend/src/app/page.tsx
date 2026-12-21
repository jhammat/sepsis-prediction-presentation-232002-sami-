"use client";

import React, { useEffect, useState } from "react";
import Header from "@/components/Header";
import HeroSection from "@/components/HeroSection";
import TriageCalculator from "@/components/TriageCalculator";
import ResearchBenchmarks from "@/components/ResearchBenchmarks";
import CohortTester from "@/components/CohortTester";
import LiteratureSection from "@/components/LiteratureSection";
import Footer from "@/components/Footer";
import { fetchHealth, fetchMetadata, MetadataResponse } from "@/lib/api";

// =========================================================================
// MAIN HOME PAGE — Connects all sections together cleanly
// To edit a specific part of the UI during presentation, open its file in:
//   frontend/src/components/Header.tsx
//   frontend/src/components/HeroSection.tsx
//   frontend/src/components/TriageCalculator.tsx
//   frontend/src/components/ResearchBenchmarks.tsx
//   frontend/src/components/CohortTester.tsx
//   frontend/src/components/LiteratureSection.tsx
//   frontend/src/components/Footer.tsx
// =========================================================================
export default function HomePage() {
  const [apiOnline, setApiOnline] = useState<boolean>(false);
  const [apiRuntime, setApiRuntime] = useState<string>("PHP 8.3 API");
  const [metadata, setMetadata] = useState<MetadataResponse | null>(null);
  const [selectedPatient, setSelectedPatient] = useState<Record<string, number> | null>(null);

  useEffect(() => {
    // Check PHP API health and fetch full 2026 research metadata on page load
    fetchHealth()
      .then((h) => {
        setApiOnline(h?.status === "ok" && h?.ml_connected !== false);
        if (h?.api_runtime) setApiRuntime(h.api_runtime);
      })
      .catch(() => setApiOnline(false));

    fetchMetadata()
      .then((m) => setMetadata(m))
      .catch(() => {});
  }, []);

  return (
    <div className="min-h-screen flex flex-col">
      {/* 1. Top Navigation Header */}
      <Header apiOnline={apiOnline} apiRuntime={apiRuntime} />

      {/* 2. Hero Banner & Key Metrics */}
      <main className="flex-1">
        <HeroSection />

        {/* 3. Live Bedside Split Conformal Triage Calculator */}
        <TriageCalculator
          schema={metadata?.schema || []}
          externalPatient={selectedPatient}
        />

        {/* 4. Hospital A -> B Ablation & Conformal Coverage Proof */}
        <ResearchBenchmarks metadata={metadata} />

        {/* 5. Untouched Emory Hospital B 20-Patient Batch Audit */}
        <CohortTester onSelectPatient={(feats) => setSelectedPatient(feats)} />

        {/* 6. 300-DPI Publication Figures & Peer-Reviewed Literature */}
        <LiteratureSection metadata={metadata} />
      </main>

      {/* 7. Page Footer */}
      <Footer />
    </div>
  );
}
