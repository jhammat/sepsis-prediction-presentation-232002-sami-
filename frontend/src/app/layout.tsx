import type { Metadata } from "next";
import "./globals.css";

// Page title and description shown in the browser tab
export const metadata: Metadata = {
  title: "SepsisLab 2026 · Conformalized Early Sepsis Triage",
  description:
    "End-to-End DevOps & Research Capstone: Hospital A -> B Debiased Early Sepsis Prediction with Split Conformal Triage and TreeSHAP.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased min-h-screen">{children}</body>
    </html>
  );
}
