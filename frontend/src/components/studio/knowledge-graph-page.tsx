"use client";

import React, { useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  GitBranch,
  Loader2,
  Network,
  Search,
  ShieldCheck,
} from "lucide-react";
import { knowledgeGraphApi, type KGQueryResponse, type KGSnapshotResponse } from "@/lib/api";
import {
  EmptyState,
  FieldLabel,
  InlineError,
  LoadingBlock,
  Panel,
  StatusPill,
  StudioPageHeader,
} from "@/components/studio/primitives";
import { cn } from "@/lib/utils";
import { useWorkspace } from "@/lib/auth-context";

const TYPE_COLORS: Record<string, string> = {
  molecule: "#ab92ff",
  compound: "#ab92ff",
  substructure: "#67d9ff",
  scaffold: "#67d9ff",
  evidence: "#10B981",
  hypothesis: "#F59E0B",
  protein: "#8B5CF6",
  transporter: "#8B5CF6",
};

function colorFor(type?: string) {
  return TYPE_COLORS[(type ?? "").toLowerCase()] ?? "#ada8bd";
}

function GraphView({
  snapshot,
  search,
}: {
  snapshot: KGSnapshotResponse;
  search: string;
}) {
  const [hovered, setHovered] = useState<string | null>(null);
  const [pinned,setPinned]=useState<string|null>(null);
  const focused=hovered??pinned;

  const layout = useMemo(() => {
    const total = snapshot.nodes.length;
    const positions = new Map<string, { x: number; y: number; r: number; node: KGSnapshotResponse["nodes"][number] }>();
    const perRing = 14;
    snapshot.nodes.forEach((node, index) => {
      const ring = Math.floor(index / perRing);
      const inRing = Math.min(perRing, total - ring * perRing);
      const angle = ((index % perRing) / Math.max(1, inRing)) * Math.PI * 2 + ring * 0.35;
      const radius = 92 + ring * 62;
      const degree = snapshot.edges.filter(
        (edge) => edge.source === node.id || edge.target === node.id,
      ).length;
      positions.set(node.id, {
        x: 360 + Math.cos(angle) * radius,
        y: 215 + Math.sin(angle) * radius,
        r: Math.min(9, 4 + degree * 0.8),
        node,
      });
    });
    return positions;
  }, [snapshot]);

  const q = search.trim().toLowerCase();
  const matches = (node: KGSnapshotResponse["nodes"][number]) =>
    !q ||
    node.id.toLowerCase().includes(q) ||
    (node.label ?? "").toLowerCase().includes(q) ||
    (node.type ?? "").toLowerCase().includes(q);

  return (
    <div className="relative">
      <svg
        viewBox="0 0 720 430"
        className="w-full rounded-xl bg-[radial-gradient(ellipse_at_center,rgba(167,139,250,0.05),transparent_65%)]"
        role="group"
        aria-label="Biomedical knowledge graph snapshot"
      >
        {snapshot.edges.map((edge, index) => {
          const source = layout.get(edge.source);
          const target = layout.get(edge.target);
          if (!source || !target) return null;
          const related =
            focused === edge.source ||
            focused === edge.target ||
            (q && (matches(source.node) || matches(target.node)));
          return (
            <line
              key={index}
              x1={source.x}
              y1={source.y}
              x2={target.x}
              y2={target.y}
              stroke={related ? "rgba(167,139,250,0.35)" : "rgba(190,180,230,0.34)"}
              strokeWidth={related ? 1.3 : 0.8}
            />
          );
        })}
        {[...layout.values()].map(({ x, y, r, node }) => {
          const dim = q ? !matches(node) : false;
          return (
            <g
              key={node.id}
              role="button" tabIndex={0} aria-pressed={pinned===node.id} aria-label={node.label||node.id}
              onClick={()=>setPinned(pinned===node.id?null:node.id)}
              onKeyDown={e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();setPinned(pinned===node.id?null:node.id);}}}
              opacity={dim ? 0.16 : 1}
              onMouseEnter={() => setHovered(node.id)}
              onMouseLeave={() => setHovered(null)}
              className="cursor-pointer"
            >
              <circle
                cx={x}
                cy={y}
                r={r + (focused === node.id ? 3 : 0)}
                fill={colorFor(node.type)}
                fillOpacity={0.85}
                stroke="#fff"
                strokeWidth={1.5}
              >
                <title>{`${node.label || node.id}${node.type ? ` · ${node.type}` : ""}`}</title>
              </circle>
              {(focused === node.id || (q && !dim)) && (
                <text
                  x={x}
                  y={y - r - 6}
                  textAnchor="middle"
                  fontSize="8.5"
                  fill="#f5f5fa"
                  className="pointer-events-none"
                >
                  {(node.label || node.id).slice(0, 22)}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      {pinned&&layout.has(pinned)&&<div className="graph-inspection"><p className="folio text-brand">Selected entity</p>
        <strong>{layout.get(pinned)?.node.label||pinned}</strong>
        <p>{layout.get(pinned)?.node.type} · {snapshot.edges.filter(e=>e.source===pinned||e.target===pinned).length} connections in this snapshot</p>
      </div>}

      <div className="mt-2 flex flex-wrap items-center gap-3 text-[12px] text-ink-faint">
        {[
          ["Molecule", "#ab92ff"],
          ["Substructure", "#67d9ff"],
          ["Evidence", "#10B981"],
          ["Hypothesis", "#F59E0B"],
        ].map(([label, color]) => (
          <span key={label} className="inline-flex items-center gap-1.5">
            <span className="size-2 rounded-full" style={{ background: color }} />
            {label}
          </span>
        ))}
        <span className="ml-auto font-mono">
          {snapshot.num_nodes} nodes · {snapshot.num_edges} edges
        </span>
      </div>
    </div>
  );
}

function DataRow({ label, value }: { label: string; value: unknown }) {
  const text =
    typeof value === "string"
      ? value
      : typeof value === "number" || typeof value === "boolean"
        ? String(value)
        : Array.isArray(value)
          ? value.map((item) => (typeof item === "string" ? item : JSON.stringify(item))).join(" · ")
          : value === null || value === undefined
            ? "—"
            : JSON.stringify(value);
  return (
    <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-2 py-1">
      <span className="truncate text-[12px] capitalize text-ink-faint">
        {label.replaceAll("_", " ")}
      </span>
      <span className="break-words text-[12px] leading-relaxed text-ink-soft">{text}</span>
    </div>
  );
}

function PathList({
  title,
  rows,
  tone,
}: {
  title: string;
  rows: Array<Record<string, unknown>>;
  tone: "evidence" | "hypothesis";
}) {
  if (rows.length === 0) {
    return (
      <p className="text-[12px] text-ink-faint">
        No {title.toLowerCase()} returned for this molecule.
      </p>
    );
  }
  return (
    <div className="space-y-2">
      {rows.map((row, index) => (
        <div
          key={index}
          className={cn(
            "rounded-xl border p-3",
            tone === "evidence" ? "border-emerald-600/12 bg-emerald-500/10" : "border-amber-600/12 bg-amber-500/10",
          )}
        >
          <div className="mb-1 flex items-center gap-2">
            <span
              className={cn(
                "size-1.5 rounded-full",
                tone === "evidence" ? "bg-emerald-500/100" : "bg-amber-500/100",
              )}
            />
            <span className="text-[12px] font-semibold uppercase tracking-[0.12em] text-ink-faint">
              {tone === "evidence" ? "Evidence path" : "Hypothesis path"} {index + 1}
            </span>
          </div>
          {Object.entries(row).map(([key, value]) => (
            <DataRow key={key} label={key} value={value} />
          ))}
        </div>
      ))}
    </div>
  );
}

export function KnowledgeGraphPage() {
  const [limit, setLimit] = useState(60);
  const [search, setSearch] = useState("");
  const [smiles, setSmiles] = useState("CC(=O)Oc1ccccc1C(=O)O");
  const [includeHypotheses, setIncludeHypotheses] = useState(false);
  const [result, setResult] = useState<KGQueryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const { user } = useWorkspace();
  const snapshotQuery = useQuery({
    enabled: !!user,
    queryKey: ["kg-snapshot", limit],
    queryFn: () => knowledgeGraphApi.snapshot(limit),
    retry: 1,
  });

  const queryMutation = useMutation({
    mutationFn: () =>
      knowledgeGraphApi.query({
        smiles: smiles.trim(),
        include_hypotheses: includeHypotheses,
      }),
    onSuccess: (data) => {
      setResult(data);
      setError(null);
    },
    onError: (err: Error) => setError(err.message),
  });

  return (
    <div className="space-y-6">
      <StudioPageHeader
        eyebrow="Field station 06 / Evidence explorer"
        title="Knowledge Graph"
        description="Explore curated relationships between chemical structures, ADME evidence, and testable hypotheses — with held-out data excluded by design."
        actions={
          result ? (
            <StatusPill tone={result.leakage_guard_active ? "positive" : "neutral"}>
              <ShieldCheck className="size-3" />
              {result.leakage_guard_active ? "Leakage guard active" : "Leakage guard off"}
            </StatusPill>
          ) : null
        }
      />

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.35fr)_minmax(0,0.9fr)]">
        {/* snapshot */}
        <Panel className="p-4 sm:p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="flex items-center gap-2 text-[13px] font-semibold text-ink">
                <Network className="size-4 text-brand" />
                Graph snapshot
              </h2>
              <p className="mt-0.5 text-[12px] text-ink-soft">
                {snapshotQuery.data?.backend
                  ? `Backend: ${snapshotQuery.data.backend}`
                  : snapshotQuery.isError
                    ? "Graph backend unavailable — showing a retry option below."
                    : "Loading graph backend…"}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <div className="relative">
                <Search className="absolute left-2.5 top-1/2 size-3 -translate-y-1/2 text-ink-faint" />
                <input
                  value={search}
                  onChange={(event) => setSearch(event.target.value)}
                  placeholder="Highlight node"
                  className="h-8 w-36 rounded-lg border border-border bg-card pl-7 pr-2 text-[12px] text-ink outline-none placeholder:text-ink-faint focus:border-brand/40"
                  aria-label="Highlight graph nodes"
                />
              </div>
              <select
                value={limit}
                onChange={(event) => setLimit(Number(event.target.value))}
                className="h-8 cursor-pointer rounded-lg border border-border bg-card px-2 text-[12px] text-ink-soft outline-none"
                aria-label="Maximum nodes"
              >
                <option value={30}>Up to 30 nodes</option>
                <option value={60}>Up to 60 nodes</option>
                <option value={120}>Up to 120 nodes</option>
              </select>
            </div>
          </div>

          <div className="mt-4">
            {snapshotQuery.isLoading && <LoadingBlock label="Loading knowledge graph" />}
            {snapshotQuery.isError && (
              <InlineError
                message="The knowledge graph snapshot could not be loaded."
                onRetry={() => snapshotQuery.refetch()}
              />
            )}
            {snapshotQuery.data && (
              <GraphView snapshot={snapshotQuery.data} search={search} />
            )}
          </div>
        </Panel>

        {/* query */}
        <div className="space-y-4">
          <Panel className="p-4 sm:p-5">
            <h2 className="flex items-center gap-2 text-[13px] font-semibold text-ink">
              <GitBranch className="size-4 text-brand" />
              Query by structure
            </h2>
            <div className="mt-4 space-y-1.5">
              <FieldLabel htmlFor="kg-smiles">SMILES structure</FieldLabel>
              <textarea
                id="kg-smiles"
                value={smiles}
                onChange={(event) => setSmiles(event.target.value)}
                rows={2}
                spellCheck={false}
                className="w-full resize-none rounded-xl border border-border bg-card px-3 py-2 font-mono text-[12px] text-ink outline-none focus:border-brand/40 focus:bg-surface focus:ring-4 focus:ring-brand/[0.08]"
              />
            </div>
            <label className="mt-3 flex cursor-pointer items-center gap-2 text-[12px] text-ink-soft">
              <input
                type="checkbox"
                checked={includeHypotheses}
                onChange={(event) => setIncludeHypotheses(event.target.checked)}
                className="size-3.5 accent-[#ab92ff]"
              />
              Include hypothesis paths
            </label>
            {error && <div className="mt-3"><InlineError message={error} /></div>}
            <button
              type="button"
              onClick={() => queryMutation.mutate()}
              disabled={queryMutation.isPending}
              className="btn-primary mt-4 h-9 w-full px-4 text-[12px] disabled:opacity-60"
            >
              {queryMutation.isPending ? (
                <Loader2 className="size-3.5 animate-spin" />
              ) : (
                <Search className="size-3.5" />
              )}
              {queryMutation.isPending ? "Querying…" : "Search graph"}
            </button>

            {result && (
              <div className="mt-4 space-y-2 border-t border-border pt-4">
                <DataRow label="InChIKey" value={result.inchikey} />
                <div className="flex flex-wrap gap-1.5 pt-1">
                  {result.matched_substructures.length > 0 ? (
                    result.matched_substructures.map((item, index) => (
                      <span
                        key={index}
                        className="rounded-full border border-science/15 bg-science/[0.06] px-2 py-0.5 font-mono text-[12px] text-science"
                      >
                        {(item.smiles as string) || (item.smarts as string) || "substructure"}
                      </span>
                    ))
                  ) : (
                    <span className="text-[12px] text-ink-faint">
                      No matched substructures recorded.
                    </span>
                  )}
                </div>
              </div>
            )}
          </Panel>

          {result && (
            <Panel className="p-4 sm:p-5">
              <h2 className="mb-3 flex items-center gap-2 text-[12.5px] font-semibold text-ink">
                Evidence &amp; hypotheses
              </h2>
              <div className="space-y-5">
                <PathList title="Evidence" rows={result.evidence_paths} tone="evidence" />
                {includeHypotheses && (
                  <PathList title="Hypotheses" rows={result.hypothesis_paths} tone="hypothesis" />
                )}
                {result.direct_molecule_records.length > 0 && (
                  <div>
                    <p className="mb-2 text-[12px] font-semibold uppercase tracking-[0.12em] text-ink-faint">
                      Direct molecule records
                    </p>
                    {result.direct_molecule_records.map((record, index) => (
                      <div key={index} className="rounded-xl border border-border p-3">
                        {Object.entries(record).map(([key, value]) => (
                          <DataRow key={key} label={key} value={value} />
                        ))}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </Panel>
          )}

          {!result && (
            <EmptyState
              icon={<GitBranch className="size-5" />}
              title="No graph query yet"
              description="Enter a SMILES structure to retrieve matched substructures and evidence paths from the curated ADME graph."
            />
          )}
        </div>
      </div>

      <p className="text-[12px] leading-relaxed text-ink-faint">
        Hypothesis paths are explicitly separated from evidence. The graph query
        accepts held-out InChIKeys to exclude, preserving evaluation integrity.
      </p>
    </div>
  );
}
