"use client";
import { StructurePane } from "./structure-pane";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  ArrowRight,
  FlaskConical,
  Loader2,
  ShieldAlert,
  Sparkles,
  TriangleAlert,
} from "lucide-react";
import {
  generativeApi,
  moleculesApi,
  type CandidateMolecule,
  type OptimizationRunResponse,
} from "@/lib/api";
import { useWorkspace } from "@/lib/auth-context";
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

function Scatter({ candidates }: { candidates: CandidateMolecule[] }) {
  const points = candidates
    .map((candidate) => ({
      x: typeof candidate.similarity === "number" ? candidate.similarity : null,
      y: typeof candidate.qed === "number" ? candidate.qed : null,
      pareto: candidate.on_pareto_front === true,
      smiles: candidate.smiles,
    }))
    .filter((p): p is { x: number; y: number; pareto: boolean; smiles: string } => p.x !== null && p.y !== null);

  if (points.length === 0) {
    return (
      <div className="flex h-64 items-center justify-center rounded-xl bg-card text-[12px] text-ink-faint">
        Candidate coordinates are not available for this run.
      </div>
    );
  }

  const pad = 0.08;
  const xMin = Math.max(0, Math.min(...points.map((p) => p.x)) - pad);
  const xMax = Math.min(1, Math.max(...points.map((p) => p.x)) + pad);
  const yMin = Math.max(0, Math.min(...points.map((p) => p.y)) - pad);
  const yMax = Math.min(1, Math.max(...points.map((p) => p.y)) + pad);
  const sx = (x: number) => 46 + ((x - xMin) / Math.max(0.0001, xMax - xMin)) * 500;
  const sy = (y: number) => 250 - ((y - yMin) / Math.max(0.0001, yMax - yMin)) * 210;

  return (
    <div>
      <svg viewBox="0 0 580 290" className="w-full" role="img" aria-label="Pareto frontier of candidate molecules">
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
          <g key={tick}>
            <line
              x1={46}
              x2={546}
              y1={250 - tick * 210}
              y2={250 - tick * 210}
              stroke="rgba(190,180,230,0.18)"
              strokeDasharray="3 4"
            />
            <text x={38} y={254 - tick * 210} textAnchor="end" fontSize="9" fill="#ada8bd">
              {(yMin + tick * (yMax - yMin)).toFixed(2)}
            </text>
          </g>
        ))}
        {[0, 0.5, 1].map((tick) => (
          <text
            key={tick}
            x={46 + tick * 500}
            y={272}
            textAnchor="middle"
            fontSize="9"
            fill="#ada8bd"
          >
            {(xMin + tick * (xMax - xMin)).toFixed(2)}
          </text>
        ))}
        <line x1={46} y1={250} x2={546} y2={250} stroke="rgba(190,180,230,0.48)" />
        <line x1={46} y1={40} x2={46} y2={250} stroke="rgba(190,180,230,0.48)" />
        <text x={296} y={287} textAnchor="middle" fontSize="9.5" fill="#b5b1c4">
          Similarity to seed
        </text>
        <text x={12} y={145} textAnchor="middle" fontSize="9.5" fill="#b5b1c4" transform="rotate(-90 12 145)">
          QED
        </text>
        {points.map((point, index) => (
          <g key={`${point.smiles}-${index}`}>
            <circle
              cx={sx(point.x)}
              cy={sy(point.y)}
              r={point.pareto ? 6 : 3.6}
              fill={point.pareto ? "#ab92ff" : "rgba(110,110,115,0.35)"}
              stroke={point.pareto ? "#FFFFFF" : "transparent"}
              strokeWidth={point.pareto ? 2 : 0}
              opacity={point.pareto ? 0.95 : 0.8}
            >
              <title>{`${point.smiles}\nsimilarity ${point.x.toFixed(2)} · QED ${point.y.toFixed(2)}`}</title>
            </circle>
            {point.pareto && (
              <circle
                cx={sx(point.x)}
                cy={sy(point.y)}
                r={11}
                fill="none"
                stroke="rgba(167,139,250,0.18)"
                strokeWidth={1.5}
              />
            )}
          </g>
        ))}
      </svg>
      <div className="mt-2 flex items-center justify-center gap-4 text-[12px] text-ink-faint">
        <span className="flex items-center gap-1.5">
          <span className="size-2 rounded-full bg-brand" /> Pareto front
        </span>
        <span className="flex items-center gap-1.5">
          <span className="size-2 rounded-full bg-ink-faint/40" /> Other candidates
        </span>
      </div>
    </div>
  );
}

function CandidateTable({ candidates }: { candidates: CandidateMolecule[] }) {
  const sorted = useMemo(
    () =>
      [...candidates]
        .sort((a, b) => {
          if (!!b.on_pareto_front !== !!a.on_pareto_front) return b.on_pareto_front ? 1 : -1;
          return (b.qed ?? 0) - (a.qed ?? 0);
        })
        .slice(0, 8),
    [candidates],
  );

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[720px] border-collapse text-left">
        <thead>
          <tr className="border-b border-border text-[12px] font-semibold uppercase tracking-[0.08em] text-ink-faint">
            <th className="py-2 pr-3">Candidate SMILES</th>
            <th className="px-3 py-2">QED</th>
            <th className="px-3 py-2">SA score</th>
            <th className="px-3 py-2">Similarity</th>
            <th className="px-3 py-2">HIA</th>
            <th className="px-3 py-2">Flags</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((candidate, index) => (
            <tr key={`${candidate.smiles}-${index}`} className="border-b border-border text-[12px]">
              <td className="max-w-[240px] truncate py-2.5 pr-3 font-mono text-[12px] text-ink" title={candidate.smiles}>
                {candidate.smiles}
              </td>
              <td className="px-3 py-2.5 font-mono text-ink-soft tabular-nums">
                {typeof candidate.qed === "number" ? candidate.qed.toFixed(3) : "—"}
              </td>
              <td className="px-3 py-2.5 font-mono text-ink-soft tabular-nums">
                {typeof candidate.sa_score === "number" ? candidate.sa_score.toFixed(2) : "—"}
              </td>
              <td className="px-3 py-2.5 font-mono text-ink-soft tabular-nums">
                {typeof candidate.similarity === "number" ? candidate.similarity.toFixed(2) : "—"}
              </td>
              <td className="px-3 py-2.5 font-mono text-ink-soft tabular-nums">
                {typeof candidate.hia_prob === "number"
                  ? `${(candidate.hia_prob * 100).toFixed(1)}%`
                  : "—"}
              </td>
              <td className="px-3 py-2.5">
                <div className="flex flex-wrap gap-1">
                  {candidate.on_pareto_front && <StatusPill tone="brand">Pareto</StatusPill>}
                  {candidate.ad_status && (
                    <StatusPill tone={candidate.ad_status === "in_domain" ? "positive" : "warning"}>
                      {candidate.ad_status.replaceAll("_", " ")}
                    </StatusPill>
                  )}
                  {(candidate.structural_alerts?.length ?? 0) > 0 && (
                    <StatusPill tone="danger">Structural alert</StatusPill>
                  )}
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function OptimizationPage() {
  const { activeProjectId, activeModelId, ensureModelReady } = useWorkspace();
  const queryClient = useQueryClient();

  const [seedId, setSeedId] = useState<string>("");
  const [inspect,setInspect]=useState("");
  const [compare,setCompare]=useState(false);
  const [seedSmiles, setSeedSmiles] = useState("");
  const [generations, setGenerations] = useState(3);
  const [population, setPopulation] = useState(10);
  const [similarity, setSimilarity] = useState(0.35);
  const [maxSa, setMaxSa] = useState(6);
  const [error, setError] = useState<string | null>(null);
  const [run, setRun] = useState<OptimizationRunResponse | null>(null);

  const moleculesQuery = useQuery({
    queryKey: ["molecules", activeProjectId, 100],
    queryFn: () => moleculesApi.list(activeProjectId!, 100),
    enabled: !!activeProjectId,
  });

  const runsQuery = useQuery({
    queryKey: ["generative-runs", activeProjectId],
    queryFn: () => generativeApi.listRuns(activeProjectId!),
    enabled: !!activeProjectId,
  });

  const optimize = useMutation({
    mutationFn: async () => {
      setError(null);
      const { projectId, modelId } = await ensureModelReady();
      let moleculeId = seedId;
      if (!moleculeId) {
        if (!seedSmiles.trim()) throw new Error("Select a seed molecule or enter a SMILES string.");
        const parsed = await moleculesApi.parse({
          project_id: projectId,
          smiles: seedSmiles.trim(),
          generate_3d: false,
        });
        moleculeId = parsed.id;
        setSeedId(parsed.id);
      }
      return generativeApi.optimize({
        project_id: projectId,
        model_id: modelId,
        seed_molecule_id: moleculeId,
        generations,
        population_size: population,
        min_similarity: similarity,
        max_sa_score: maxSa,
      });
    },
    onSuccess: (result) => {
      setRun(result);
      queryClient.invalidateQueries({ queryKey: ["generative-runs"] });
      toast.success(`Generated ${result.all_candidates_json?.length ?? 0} candidates`);
    },
    onError: (err: Error) => {
      setError(err.message);
      toast.error(err.message);
    },
  });

  const candidates = run?.all_candidates_json ?? [];
  const seed=useQuery({queryKey:["comparison-seed",run?.seed_molecule_id],enabled:!!run,queryFn:()=>moleculesApi.get(run!.seed_molecule_id)});
  const chosen=candidates.find(c=>c.smiles===inspect)??candidates[0];
  const pareto = run?.pareto_front_json ?? [];

  return (
    <div className="space-y-6">
      <StudioPageHeader
        eyebrow="Field station 03 / Candidate design"
        title="Molecular Optimization"
        description="Generate constrained analogues from a seed molecule, then compare candidates against similarity, drug-likeness, and synthetic accessibility."
        actions={
          <StatusPill tone="warning">
            <TriangleAlert className="size-3" />
            Research candidates only
          </StatusPill>
        }
      />

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_320px]">
        <div className="space-y-5">
          <Panel className="p-5">
            <h2 className="flex items-center gap-2 text-[13.5px] font-semibold text-ink">
              <FlaskConical className="size-4 text-brand" />
              Optimization setup
            </h2>

            <div className="mt-4 grid gap-4 md:grid-cols-2">
              <div className="space-y-1.5">
                <FieldLabel htmlFor="seed-select">Seed molecule</FieldLabel>
                <select
                  id="seed-select"
                  value={seedId}
                  onChange={(event) => setSeedId(event.target.value)}
                  className="h-10 w-full rounded-xl border border-border bg-card px-3 text-[12px] text-ink outline-none focus:border-brand/40 focus:bg-surface"
                >
                  <option value="">Enter SMILES below…</option>
                  {(moleculesQuery.data ?? []).map((molecule) => (
                    <option key={molecule.id} value={molecule.id}>
                      {molecule.name || molecule.standardized_smiles.slice(0, 30)}
                    </option>
                  ))}
                </select>
                <input
                  value={seedSmiles}
                  onChange={(event) => setSeedSmiles(event.target.value)}
                  placeholder="…or paste a SMILES string"
                  spellCheck={false}
                  className="h-10 w-full rounded-xl border border-border bg-card px-3 font-mono text-[12px] text-ink outline-none placeholder:font-sans placeholder:text-ink-faint focus:border-brand/40 focus:bg-surface"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="space-y-1.5">
                  <FieldLabel htmlFor="generations" hint={`${generations}`}>
                    Generations
                  </FieldLabel>
                  <input
                    id="generations"
                    type="range"
                    min={1}
                    max={8}
                    value={generations}
                    onChange={(event) => setGenerations(Number(event.target.value))}
                    className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-muted accent-[#ab92ff]"
                  />
                </div>
                <div className="space-y-1.5">
                  <FieldLabel htmlFor="population" hint={`${population}`}>
                    Population
                  </FieldLabel>
                  <input
                    id="population"
                    type="range"
                    min={5}
                    max={40}
                    step={5}
                    value={population}
                    onChange={(event) => setPopulation(Number(event.target.value))}
                    className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-muted accent-[#ab92ff]"
                  />
                </div>
                <div className="space-y-1.5">
                  <FieldLabel htmlFor="similarity" hint={similarity.toFixed(2)}>
                    Min. similarity
                  </FieldLabel>
                  <input
                    id="similarity"
                    type="range"
                    min={0.1}
                    max={0.9}
                    step={0.05}
                    value={similarity}
                    onChange={(event) => setSimilarity(Number(event.target.value))}
                    className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-muted accent-[#ab92ff]"
                  />
                </div>
                <div className="space-y-1.5">
                  <FieldLabel htmlFor="maxsa" hint={maxSa.toFixed(1)}>
                    Max. SA score
                  </FieldLabel>
                  <input
                    id="maxsa"
                    type="range"
                    min={2}
                    max={10}
                    step={0.5}
                    value={maxSa}
                    onChange={(event) => setMaxSa(Number(event.target.value))}
                    className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-muted accent-[#ab92ff]"
                  />
                </div>
              </div>
            </div>

            {error && <div className="mt-4"><InlineError message={error} onRetry={() => optimize.mutate()} /></div>}

            <div className="mt-5 flex flex-col gap-3 border-t border-border pt-4 sm:flex-row sm:items-center sm:justify-between">
              <p className="max-w-lg text-[12px] leading-relaxed text-ink-faint">
                Candidates are generated with medchem-aware edits and ranked on a
                Pareto front. All candidates require experimental validation.
              </p>
              <button
                type="button"
                onClick={() => optimize.mutate()}
                disabled={optimize.isPending}
                className="btn-primary h-10 shrink-0 px-4 text-[12px] disabled:opacity-60"
              >
                {optimize.isPending ? (
                  <Loader2 className="size-3.5 animate-spin" />
                ) : (
                  <Sparkles className="size-3.5" />
                )}
                {optimize.isPending ? "Optimizing…" : run ? "Run again" : "Run optimization"}
              </button>
            </div>
            {!activeModelId && !optimize.isPending && (
              <p className="mt-3 rounded-lg bg-amber-500/10 px-3 py-2 text-[12px] text-amber-300">
                No active model yet. Running an optimization will prepare the
                reference model automatically; the first run may take a few minutes.
              </p>
            )}
          </Panel>

          {optimize.isPending && <LoadingBlock label="Generating and scoring candidates" />}

          {!optimize.isPending && run && (
            <div className="space-y-4">
              <Panel className="p-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-[13.5px] font-semibold text-ink">Pareto frontier</h2>
                    <p className="mt-0.5 text-[12px] text-ink-soft">
                      Similarity to the seed versus drug-likeness (QED). Highlighted
                      points are non-dominated.
                    </p>
                  </div>
                  <div className="flex gap-2">
                    <StatusPill tone="brand">{pareto.length} Pareto</StatusPill>
                    <StatusPill>{candidates.length} candidates</StatusPill>
                  </div>
                </div>
                <div className="mt-4">
                  <Scatter candidates={candidates} />
                </div>
              </Panel>

              <Panel className="p-5">
                <h2 className="text-[13.5px] font-semibold text-ink">Candidate comparison</h2>
                <p className="mt-0.5 mb-4 text-[12px] text-ink-soft">
                  Top candidates ranked by Pareto membership, then QED.
                </p>
                <CandidateTable candidates={candidates} />
                {chosen&&<details className="mt-4" onToggle={e=>setCompare(e.currentTarget.open)}><summary>Inspect seed and candidate structures</summary>
                  <label className="mt-3 block text-sm">Candidate <select className="bench-select max-w-full" value={chosen.smiles} onChange={e=>setInspect(e.target.value)}>{candidates.map((c,i)=><option key={i} value={c.smiles}>{i+1} · {c.smiles}</option>)}</select></label>
                  <div className="mt-4 grid gap-3 xl:grid-cols-2">
                    {compare&&seed.data&&<StructurePane name="Seed compound" smiles={seed.data.standardized_smiles}/>}
                    {compare&&<StructurePane name="Selected candidate" smiles={chosen.smiles}/>}
                  </div></details>}
                <div className="mt-4 flex items-start gap-2 rounded-lg bg-amber-500/10 px-3 py-2 text-[12px] leading-relaxed text-amber-300">
                  <ShieldAlert className="mt-0.5 size-3.5 shrink-0" />
                  Computational candidates — synthesizability, safety, and ADME
                  properties must be confirmed experimentally.
                </div>
              </Panel>
            </div>
          )}

          {!optimize.isPending && !run && (
            <EmptyState
              icon={<FlaskConical className="size-5" />}
              title="No optimization run selected"
              description="Choose a seed molecule and run an optimization, or open a previous run from the sidebar."
            />
          )}
        </div>

        <aside className="space-y-4">
          <Panel>
            <div className="border-b border-border px-4 py-3">
              <h2 className="text-[12px] font-semibold uppercase tracking-[0.14em] text-ink-faint">
                Previous runs
              </h2>
            </div>
            <div className="max-h-[520px] overflow-y-auto p-2">
              {runsQuery.isLoading && <p className="px-2 py-4 text-[12px] text-ink-faint">Loading…</p>}
              {!runsQuery.isLoading && (runsQuery.data ?? []).length === 0 && (
                <p className="px-2 py-4 text-[12px] leading-relaxed text-ink-faint">
                  No previous optimization runs in this project.
                </p>
              )}
              {(runsQuery.data ?? []).map((past) => (
                <button
                  key={past.id}
                  type="button"
                  onClick={() => setRun(past)}
                  className={cn(
                    "w-full rounded-xl px-2.5 py-2.5 text-left transition-colors hover:bg-muted",
                    run?.id === past.id && "bg-brand/[0.06]",
                  )}
                >
                  <p className="text-[12px] font-medium text-ink">
                    {past.all_candidates_json?.length ?? 0} candidates
                  </p>
                  <p className="mt-0.5 text-[12px] text-ink-faint">
                    {new Date(past.created_at).toLocaleString()}
                  </p>
                </button>
              ))}
            </div>
          </Panel>

          <Panel className="p-4">
            <h2 className="text-[12px] font-semibold uppercase tracking-[0.14em] text-ink-faint">
              How it works
            </h2>
            <ol className="mt-3 space-y-2.5 text-[12px] leading-relaxed text-ink-soft">
              <li><span className="font-medium text-ink">1.</span> Generate constrained analogues around the seed.</li>
              <li><span className="font-medium text-ink">2.</span> Score each candidate with the multimodal model.</li>
              <li><span className="font-medium text-ink">3.</span> Keep non-dominated candidates on a Pareto front.</li>
            </ol>
            <Link href="/analysis" className="mt-4 inline-flex items-center gap-1.5 text-[12px] font-medium text-brand">
              Analyze the seed first
              <ArrowRight className="size-3" />
            </Link>
          </Panel>
        </aside>
      </div>
    </div>
  );
}
