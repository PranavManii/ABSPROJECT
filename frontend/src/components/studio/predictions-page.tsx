"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import {
  ArrowRight,
  ChevronDown,
  LineChart,
  Search,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { moleculesApi, predictionsApi } from "@/lib/api";
import { useWorkspace } from "@/lib/auth-context";
import { formatFixed, formatPercent, isFiniteNumber, safeBarValue } from "@/lib/format";
import {
  Bar,
  EmptyState,
  LoadingBlock,
  Panel,
  StatusPill,
  StudioPageHeader,
} from "@/components/studio/primitives";
import { cn } from "@/lib/utils";

function domainTone(status?: string) {
  if (status === "in_domain") return "positive" as const;
  if (status === "warning_boundary") return "warning" as const;
  return "danger" as const;
}

function domainLabel(status?: string) {
  if (status === "in_domain") return "In domain";
  if (status === "warning_boundary") return "Boundary";
  return "Out of domain";
}

export function PredictionsPage() {
  const { activeProjectId } = useWorkspace();
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<"all" | "in_domain" | "warning_boundary" | "out_of_domain">("all");
  const [expanded, setExpanded] = useState<string | null>(null);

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
        name: molecule.name || molecule.standardized_smiles.slice(0, 22),
        smiles: molecule.standardized_smiles,
        formula: molecule.molecular_formula,
      }),
    );
    return map;
  }, [moleculesQuery.data]);

  const predictions = useMemo(
    () => predictionsQuery.data ?? [],
    [predictionsQuery.data],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return predictions.filter((prediction) => {
      const molecule = moleculeMap.get(prediction.molecule_id);
      const matchesQuery =
        !q ||
        molecule?.name.toLowerCase().includes(q) ||
        molecule?.smiles.toLowerCase().includes(q) ||
        prediction.id.toLowerCase().includes(q);
      const matchesFilter =
        filter === "all" || prediction.applicability_domain_json?.status === filter;
      return matchesQuery && matchesFilter;
    });
  }, [predictions, moleculeMap, query, filter]);

  const stats = useMemo(() => {
    if (predictions.length === 0) return null;
    const hiaValues = predictions
      .map((p) => p.outputs_json?.hia_prob)
      .filter(isFiniteNumber);
    const avgHia =
      hiaValues.length > 0
        ? (hiaValues.reduce((sum, v) => sum + v, 0) / hiaValues.length) * 100
        : null;
    const inDomain = predictions.filter(
      (p) => p.applicability_domain_json?.status === "in_domain",
    ).length;
    return {
      total: predictions.length,
      avgHia,
      inDomain,
      inDomainPct: (inDomain / predictions.length) * 100,
    };
  }, [predictions]);

  return (
    <div className="space-y-6">
      <StudioPageHeader
        eyebrow="Field station 02 / Prediction archive"
        title="Prediction Results"
        description="Review previous predictions with absorption, bioavailability, reliability, and mechanistic context. Results are stored per project."
        actions={
          <Link href="/analysis" className="btn-primary h-9 px-4 text-[12px]">
            New analysis
            <ArrowRight className="size-3.5" />
          </Link>
        }
      />

      {stats && (
        <div className="lab-summary">
          {[
            { label: "Stored predictions", value: stats.total.toString() },
            { label: "Mean HIA probability", value: isFiniteNumber(stats.avgHia) ? `${stats.avgHia.toFixed(1)}%` : "Unavailable" },
            { label: "In applicability domain", value: `${stats.inDomainPct.toFixed(0)}%` },
          ].map((stat) => (
            <div key={stat.label}>
              <p className="text-[12px] font-medium uppercase tracking-[0.12em] text-ink-faint">
                {stat.label}
              </p>
              <p className="mt-1 font-mono text-[22px] font-semibold tracking-[-0.02em] text-ink tabular-nums">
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
              placeholder="Search by molecule, SMILES, or prediction ID"
              className="h-9 w-full rounded-xl border border-border bg-card pl-9 pr-3 text-[12px] text-ink outline-none transition-shadow placeholder:text-ink-faint focus:border-brand/40 focus:bg-surface focus:ring-4 focus:ring-brand/[0.08]"
              aria-label="Search predictions"
            />
          </div>
          <div className="flex flex-wrap gap-1.5">
            {[
              ["all", "All"],
              ["in_domain", "In domain"],
              ["warning_boundary", "Boundary"],
              ["out_of_domain", "Out of domain"],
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

        <div className="p-4">
          {predictionsQuery.isLoading && <LoadingBlock label="Loading predictions" />}

          {!predictionsQuery.isLoading && predictions.length === 0 && (
            <EmptyState
              icon={<LineChart className="size-5" />}
              title="No predictions yet"
              description="Run your first molecular analysis to create a prediction record. It will appear here automatically."
              action={
                <Link href="/analysis" className="btn-primary h-9 px-4 text-[12px]">
                  Open Molecular Analysis
                  <ArrowRight className="size-3.5" />
                </Link>
              }
            />
          )}

          {!predictionsQuery.isLoading && predictions.length > 0 && filtered.length === 0 && (
            <p className="py-10 text-center text-[12px] text-ink-soft">
              No predictions match this search or filter.
            </p>
          )}

          <div className="space-y-2">
            {filtered.map((prediction) => {
              const molecule = moleculeMap.get(prediction.molecule_id);
              const out = prediction.outputs_json;
              const domain = prediction.applicability_domain_json;
              const open = expanded === prediction.id;
              return (
                <div
                  key={prediction.id}
                  className={cn(
                    "rounded-xl border transition-colors",
                    open ? "border-brand/20 bg-brand/[0.02]" : "border-border bg-surface",
                  )}
                >
                  <button
                    type="button"
                    onClick={() => setExpanded(open ? null : prediction.id)}
                    aria-expanded={open}
                    className="flex w-full items-center gap-3 px-4 py-3 text-left"
                  >
                    <span className="hidden size-8 shrink-0 items-center justify-center rounded-lg bg-muted text-ink-soft sm:flex">
                      {domain?.status === "in_domain" ? (
                        <ShieldCheck className="size-4 text-emerald-300" />
                      ) : (
                        <ShieldAlert className="size-4 text-amber-300" />
                      )}
                    </span>
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-[12.5px] font-medium text-ink">
                        {molecule?.name || "Unknown molecule"}
                        {molecule?.formula && (
                          <span className="ml-2 font-mono text-[12px] font-normal text-ink-faint">
                            {molecule.formula}
                          </span>
                        )}
                      </p>
                      <p className="mt-0.5 truncate font-mono text-[12px] text-ink-faint">
                        {molecule?.smiles || prediction.molecule_id}
                      </p>
                    </div>
                    <div className="hidden gap-6 text-right sm:flex">
                      <div>
                        <p className="text-[12px] text-ink-faint">HIA</p>
                        <p className="font-mono text-[12px] font-semibold text-ink tabular-nums">
                          {formatPercent(out?.hia_prob, 1, "—")}
                        </p>
                      </div>
                      <div>
                        <p className="text-[12px] text-ink-faint">HOB &gt; 50%</p>
                        <p className="font-mono text-[12px] font-semibold text-ink tabular-nums">
                          {formatPercent(out?.hob_50_prob, 1, "—")}
                        </p>
                      </div>
                    </div>
                    <StatusPill tone={domainTone(domain?.status)}>
                      {domainLabel(domain?.status)}
                    </StatusPill>
                    <ChevronDown
                      className={cn(
                        "size-4 shrink-0 text-ink-faint transition-transform duration-300",
                        open && "rotate-180",
                      )}
                    />
                  </button>

                  {open && (
                    <div className="space-y-4 border-t border-border px-4 py-4">
                      <div className="grid gap-4 md:grid-cols-2">
                        <div>
                          <p className="text-[12px] font-medium text-ink">Absorption</p>
                          <div className="mt-1.5 flex items-baseline justify-between">
                            <span className="font-mono text-[20px] font-semibold text-ink tabular-nums">
                              {formatPercent(out?.hia_prob, 1, "Unavailable")}
                            </span>
                            <span className="text-[12px] text-ink-faint">
                              probability, not measured
                            </span>
                          </div>
                          <Bar value={safeBarValue(out?.hia_prob, 100)} className="mt-1.5" />
                        </div>
                        <div>
                          <p className="text-[12px] font-medium text-ink">Oral bioavailability</p>
                          <div className="mt-2 space-y-2">
                            <div className="flex items-center gap-2 text-[12px]">
                              <span className="w-12 text-ink-faint">&gt;20%</span>
                              <Bar value={safeBarValue(out?.hob_20_prob, 100)} />
                              <span className="w-12 text-right font-mono text-ink tabular-nums">
                                {formatPercent(out?.hob_20_prob, 1, "—")}
                              </span>
                            </div>
                            <div className="flex items-center gap-2 text-[12px]">
                              <span className="w-12 text-ink-faint">&gt;50%</span>
                              <Bar value={safeBarValue(out?.hob_50_prob, 100)} tone="science" />
                              <span className="w-12 text-right font-mono text-ink tabular-nums">
                                {formatPercent(out?.hob_50_prob, 1, "—")}
                              </span>
                            </div>
                          </div>
                        </div>
                      </div>

                      <div className="grid gap-3 border-t border-border pt-3 sm:grid-cols-3">
                        <div>
                          <p className="text-[12px] text-ink-faint">Nearest training similarity</p>
                          <p className="font-mono text-[12px] text-ink tabular-nums">
                            {formatFixed(domain?.max_tanimoto, 3, "—")}
                          </p>
                        </div>
                        <div>
                          <p className="text-[12px] text-ink-faint">90% HOB interval</p>
                          <p className="font-mono text-[12px] text-ink tabular-nums">
                            {prediction.uncertainty_json?.hob_conformal_interval?.available &&
                            isFiniteNumber(prediction.uncertainty_json.hob_conformal_interval.lower) &&
                            isFiniteNumber(prediction.uncertainty_json.hob_conformal_interval.upper)
                              ? `${prediction.uncertainty_json.hob_conformal_interval.lower.toFixed(1)}–${prediction.uncertainty_json.hob_conformal_interval.upper.toFixed(1)}%`
                              : "Unavailable"}
                          </p>
                        </div>
                        <div>
                          <p className="text-[12px] text-ink-faint">Mechanistic F</p>
                          <p className="font-mono text-[12px] text-ink tabular-nums">
                            {formatFixed(prediction.pk_factors_json?.f_total, 3, "—")}
                          </p>
                        </div>
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border pt-3">
                        <p className="text-[12px] text-ink-faint">
                          Created {new Date(prediction.created_at).toLocaleString()}
                        </p>
                        {molecule?.smiles && (
                          <Link
                            href={`/analysis?smiles=${encodeURIComponent(molecule.smiles)}&name=${encodeURIComponent(molecule.name)}`}
                            className="inline-flex items-center gap-1.5 text-[12px] font-medium text-brand"
                          >
                            Re-run this molecule
                            <ArrowRight className="size-3" />
                          </Link>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </Panel>
    </div>
  );
}
