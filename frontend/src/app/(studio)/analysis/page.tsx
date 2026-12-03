import React from "react";
import { AnalysisWorkspace } from "@/components/studio/analysis-workspace";

export const metadata = { title: "Molecular Analysis" };

export default async function AnalysisPage({
  searchParams,
}: {
  searchParams: Promise<{ smiles?: string; name?: string }>;
}) {
  const params = await searchParams;
  return (
    <AnalysisWorkspace
      key={`${params.smiles ?? ""}|${params.name ?? ""}`}
      initialSmiles={params.smiles}
      initialName={params.name}
    />
  );
}
