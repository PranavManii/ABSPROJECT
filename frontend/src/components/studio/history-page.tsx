"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight, History, Search } from "lucide-react";
import { moleculesApi, predictionsApi } from "@/lib/api";
import { useWorkspace } from "@/lib/auth-context";
import { formatPercent, isFiniteNumber } from "@/lib/format";
import {
  EmptyState,
  LoadingBlock,
  Panel,
  StatusPill,
  StudioPageHeader,
} from "@/components/studio/primitives";
import { cn } from "@/lib/utils";

const WEEK_MS = 7 * 24 * 60 * 60 * 1000;
// Captured once when the module loads so render stays pure.
const SESSION_STARTED_AT = Date.now();

export function HistoryPage() {
  const { activeProjectId } = useWorkspace();
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<"all" | "likely" | "uncertain" | "out">("all");

  const predictionsQuery = useQuery({
    queryKey: ["predictions", activeProjectId, 50],
    queryFn: () => predictionsApi.list(activeProjectId!, 50),
    enabled: !!activeProjectId,
  });

  const moleculesQuery = useQuery({
    queryKey: ["molecules", activeProjectId, 100],
    queryFn: () => moleculesApi.list(activeProjectId!, 100),
    enabled: !!activeProjectId,
  });

  const moleculeMap = useMemo(() => {
    const map = new Map<string, { name: string; smiles: string; formula: string | null }>();
    (moleculesQuery.data ?? []).forEach((molecule) =>
      map.set(molecule.id, {
        name: molecule.name || molecule.standardized_smiles.slice(0, 24),
        smiles: molecule.standardized_smiles,
        formula: molecule.molecular_formula,
      }),
    );
    return map;
  }, [moleculesQuery.data]);

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    return [...(predictionsQuery.data ?? [])]
      .sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime())
      .filter((prediction) => {
        const molecule = moleculeMap.get(prediction.molecule_id);
        const out = prediction.outputs_json;
        const matches =
          !q ||
          molecule?.name.toLowerCase().includes(q) ||
          molecule?.smiles.toLowerCase().includes(q) ||
          prediction.id.toLowerCase().includes(q);
        if (!matches) return false;
        if (filter === "likely") return isFiniteNumber(out?.hia_prob) && out.hia_prob >= 0.75;
        if (filter === "uncertain") return prediction.applicability_domain_json?.status !== "in_domain";
        if (filter === "out") return prediction.applicability_domain_json?.status === "out_of_domain";
        return true;
      });
  }, [predictionsQuery.data, moleculeMap, query, filter]);

  const summary = useMemo(() => {
    const all = predictionsQuery.data ?? [];
    if (all.length === 0) return null;
    const weekAgo = SESSION_STARTED_AT - WEEK_MS;
    return {
      total: all.length,
      thisWeek: all.filter((p) => new Date(p.created_at).getTime() > weekAgo).length,
      uniqueMolecules: new Set(all.map((p) => p.molecule_id)).size,
    };
  }, [predictionsQuery.data]);

  return (
    <div className="space-y-6">
      <StudioPageHeader
        eyebrow="Field station 07 / Project notebook"
        title="Analysis History"
        description="Every analysis is captured with its prediction, reliability context, and a direct path back to the molecule."
        actions={
          <Link href="/analysis" className="btn-primary h-9 px-4 text-[12px]">
            New analysis
            <ArrowRight className="size-3.5" />
          </Link>
        }
      />

      {summary && (
        <div className="lab-summary">
          {[
            { label: "Total analyses", value: summary.total },
            { label: "This week", value: summary.thisWeek },
            { label: "Unique molecules", value: summary.uniqueMolecules },
          ].map((stat) => (
            <div key={stat.label}>
              <p className="text-[12px] font-medium uppercase tracking-[0.12em] text-ink-faint">
                {stat.label}
              </p>
              <p className="mt-1 font-mono text-[22px] font-semibold text-ink tabular-nums">
                {stat.value}
              </p>
            </div>
          ))}
        </div>
      )}

      <Panel>
        <div className="flex flex-col gap-3 border-b border-border p-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="relative w-full max-w-sm">
            <Search className="absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-ink-faint" />
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search history"
              className="h-9 w-full rounded-xl border border-border bg-card pl-9 pr-3 text-[12px] text-ink outline-none placeholder:text-ink-faint focus:border-brand/40 focus:bg-surface focus:ring-4 focus:ring-brand/[0.08]"
              aria-label="Search analysis history"
            />
          </div>
          <div className="flex flex-wrap gap-1.5">
            {[
              ["all", "All"],
              ["likely", "High HIA"],
              ["uncertain", "Needs review"],
              ["out", "Out of domain"],
            ].map(([value, label]) => (
              <button
                key={value}
                type="button"
                onClick={() => setFilter(value as typeof filter)}
                className={cn(
                  "rounded-full border px-2.5 py-1 text-[12px] font-medium transition-colors",
                  filter === value
                    ? "border-ink bg-primary text-white"
                    : "border-border bg-surface text-ink-soft hover:text-ink",
                )}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {predictionsQuery.isLoading && (
          <div className="p-4">
            <LoadingBlock label="Loading history" />
          </div>
        )}

        {!predictionsQuery.isLoading && rows.length === 0 && (
          <div className="p-4">
            <EmptyState
              icon={<History className="size-5" />}
              title={predictionsQuery.data?.length ? "Nothing matches this filter" : "No analysis history yet"}
              description={
                predictionsQuery.data?.length
                  ? "Try a different search term or filter."
                  : "Run your first molecular analysis and it will be recorded here automatically."
              }
              action={
                !predictionsQuery.data?.length ? (
                  <Link href="/analysis" className="btn-primary h-9 px-4 text-[12px]">
                    Open Molecular Analysis
                    <ArrowRight className="size-3.5" />
                  </Link>
                ) : undefined
              }
            />
          </div>
        )}

        {rows.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[760px] border-collapse text-left">
              <thead>
                <tr className="border-b border-border text-[12px] font-semibold uppercase tracking-[0.1em] text-ink-faint">
                  <th className="px-4 py-2.5">Molecule</th>
                  <th className="px-4 py-2.5">Date</th>
                  <th className="px-4 py-2.5">HIA</th>
                  <th className="px-4 py-2.5">HOB &gt; 50%</th>
                  <th className="px-4 py-2.5">Reliability</th>
                  <th className="px-4 py-2.5 text-right">Action</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((prediction) => {
                  const molecule = moleculeMap.get(prediction.molecule_id);
                  const out = prediction.outputs_json;
                  const status = prediction.applicability_domain_json?.status;
                  return (
                    <tr
                      key={prediction.id}
                      className="border-b border-border transition-colors last:border-0 hover:bg-card"
                    >
                      <td className="px-4 py-3">
                        <p className="text-[12px] font-medium text-ink">
                          {molecule?.name || "Unknown molecule"}
                        </p>
                        <p className="mt-0.5 max-w-[240px] truncate font-mono text-[12px] text-ink-faint">
                          {molecule?.smiles || prediction.molecule_id}
                        </p>
                      </td>
                      <td className="px-4 py-3 text-[12px] text-ink-soft">
                        {new Date(prediction.created_at).toLocaleDateString(undefined, {
                          month: "short",
                          day: "numeric",
                          year: "numeric",
                        })}
                      </td>
                      <td className="px-4 py-3 font-mono text-[12px] text-ink tabular-nums">
                        {formatPercent(out?.hia_prob, 1, "—")}
                      </td>
                      <td className="px-4 py-3 font-mono text-[12px] text-ink tabular-nums">
                        {formatPercent(out?.hob_50_prob, 1, "—")}
                      </td>
                      <td className="px-4 py-3">
                        <StatusPill
                          tone={
                            status === "in_domain"
                              ? "positive"
                              : status === "warning_boundary"
                                ? "warning"
                                : "danger"
                          }
                        >
                          {(status ?? "unknown").replaceAll("_", " ")}
                        </StatusPill>
                      </td>
                      <td className="px-4 py-3 text-right">
                        {molecule?.smiles ? (
                          <Link
                            href={`/analysis?smiles=${encodeURIComponent(molecule.smiles)}&name=${encodeURIComponent(molecule.name)}`}
                            className="inline-flex items-center gap-1 text-[12px] font-medium text-brand"
                          >
                            Re-run
                            <ArrowRight className="size-3" />
                          </Link>
                        ) : (
                          <span className="text-[12px] text-ink-faint">—</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <p className="text-[12px] leading-relaxed text-ink-faint">
        History is scoped to the active project. Predictions are probabilistic
        research estimates and should not be treated as measured values.
      </p>
    </div>
  );
}
