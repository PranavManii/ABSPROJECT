"use client";

import React, { useState } from "react";
import Link from "next/link";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  ArrowRight,
  Check,
  ChevronDown,
  Loader2,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Upload,
} from "lucide-react";
import { moleculesApi, predictionsApi, type MoleculeDetailResponse, type PredictionOutputs, type PredictionResponse } from "@/lib/api";
import { useWorkspace } from "@/lib/auth-context";
import { formatFixed, formatPercent, isFiniteNumber, safeBarValue } from "@/lib/format";
import { StructurePane } from "./structure-pane";
import { Term } from "@/components/site/term";
import { CountUp } from "@/components/motion/reveal";
import {
  Bar,
  FieldLabel,
  InlineError,
  Panel,
  StatusPill,
  StudioPageHeader,
} from "@/components/studio/primitives";
import { cn } from "@/lib/utils";

const EXAMPLES = [
  { name: "Aspirin", smiles: "CC(=O)Oc1ccccc1C(=O)O", note: "Analgesic · acidic" },
  { name: "Dolo 650 (Paracetamol)", smiles: "CC(=O)Nc1ccc(O)cc1", note: "Analgesic / antipyretic · phenolic" },
  { name: "Ibuprofen", smiles: "CC(C)Cc1ccc(cc1)C(C)C(=O)O", note: "NSAID · lipophilic" },
  { name: "Cetirizine", smiles: "O=C(O)COCCN1CCN(C(c2ccccc2)c2ccc(Cl)cc2)CC1", note: "Antihistamine · zwitterionic" },
  { name: "Amoxicillin", smiles: "CC1(C)S[C@@H]2[C@H](NC(=O)[C@H](N)c3ccc(O)cc3)C(=O)N2[C@H]1C(=O)O", note: "Beta-lactam antibiotic · zwitterionic" },
  { name: "Omeprazole", smiles: "COc1ccc2nc(S(=O)Cc3ncc(C)c(OC)c3C)[nH]c2c1", note: "PPI · heterocyclic sulfoxide" },
  { name: "Caffeine", smiles: "Cn1cnc2c1c(=O)n(C)c(=O)n2C", note: "Stimulant · heterocycle" },
  { name: "Diclofenac", smiles: "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl", note: "NSAID · acidic dichloroaniline" },
  { name: "Metformin", smiles: "CN(C)C(=N)NC(=N)N", note: "Antidiabetic · basic" },
  { name: "Warfarin", smiles: "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O", note: "Anticoagulant" },
];

const MODALITY_LABELS = ["Sequence", "Graph", "3D conformer", "Physicochemical"];

function interpretHIA(out: PredictionOutputs) {
  const t = out.decision_thresholds?.hia_binary;
  const threshNote = isFiniteNumber(t) ? ` (model threshold ${(t * 100).toFixed(1)}%)` : "";
  if (out.hia_binary === 1) {
    return `Classified as likely absorbed across the human intestinal lining${threshNote}.`;
  }
  return `Classified as limited intestinal absorption${threshNote}; solubility, polarity, or permeability may restrict uptake.`;
}

function interpretHOB(out: PredictionOutputs) {
  if (out.hob_50_binary === 1) {
    return "Classified as likely to exceed 50% oral bioavailability at the checkpoint's validated thresholds.";
  }
  if (out.hob_20_binary === 1) {
    return "Classified as likely to exceed 20% oral bioavailability, though first-pass clearance may keep exposure below 50%.";
  }
  return "Classified below the 20% oral bioavailability threshold; limited absorption or first-pass metabolism may cap exposure.";
}

export function AnalysisWorkspace({
  initialSmiles,
  initialName,
}: {
  initialSmiles?: string;
  initialName?: string;
}) {
  const { mode, activeProjectId, activeModelId, models, ensureModelReady } = useWorkspace();
  const activeModel = models.find((m) => m.id === activeModelId);
  const queryClient = useQueryClient();

  const [smiles, setSmiles] = useState(initialSmiles ?? "CC(=O)Oc1ccccc1C(=O)O");
  const [name, setName] = useState(initialName ?? (initialSmiles ? "" : "Aspirin"));
  const [progressMsg, setProgressMsg] = useState<string | null>(null);
  const [phase, setPhase] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [submitted, setSubmitted] = useState("");
  const [count,setCount] = useState(3);
  const [tab,setTab] = useState("Overview");
  const [molecule, setMolecule] = useState<MoleculeDetailResponse | null>(null);
  const [savedPrediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [optionOverride, setOptionOverride] = useState<{mode:string;open:boolean}|null>(null);
  const showAdvanced=optionOverride?.mode===mode?optionOverride.open:mode==="advanced";
  const prediction = submitted === smiles.trim() && savedPrediction?.project_id === activeProjectId ? savedPrediction : null;

  const [modalities, setModalities] = useState<[boolean, boolean, boolean, boolean]>([true, true, true, true]);
  const [doseNorm, setDoseNorm] = useState(0);
  const [solEnhancer, setSolEnhancer] = useState(0);
  const [gastricPh, setGastricPh] = useState(0);
  const [transitTime, setTransitTime] = useState(0);
  const [hepaticQh, setHepaticQh] = useState(0);

  const { data: recent = [] } = useQuery({
    queryKey: ["molecules", activeProjectId],
    queryFn: () => moleculesApi.list(activeProjectId!, 12),
    enabled: !!activeProjectId,
  });

  const analyze = useMutation({
    mutationFn: async () => {
      const clean = smiles.trim();
      if (!clean) throw new Error("Enter a SMILES string before running an analysis.");
      setError(null);

      setPhase(0);
      setProgressMsg("Preparing the research workspace and model…");
      const { projectId, modelId } = await ensureModelReady((message) => setProgressMsg(message));

      setPhase(1);
      setProgressMsg("Standardizing the structure and generating conformers…");
      const parsed = await moleculesApi.parse({
        project_id: projectId,
        smiles: clean,
        name: name.trim() || undefined,
        remove_salts: true,
        generate_3d: true,
        num_conformers: count,
      });

      setPhase(2);
      setProgressMsg("Running multimodal fusion and biological expert routing…");
      const result = await predictionsApi.predict({
        project_id: projectId,
        model_id: modelId,
        molecule_id: parsed.id,
        use_mc_dropout: true,
        available_modalities: modalities,
        physiological_params: showAdvanced
          ? {
              dose_mg_norm: doseNorm,
              solubility_enhancer: solEnhancer,
              gastric_ph_norm: gastricPh,
              transit_time_norm: transitTime,
              hepatic_qh_norm: hepaticQh,
            }
          : undefined,
      });

      return { parsed, result, clean };
    },
    onSuccess: ({ parsed, result, clean }) => {
      setSubmitted(clean);
      setTab("Overview");
      setMolecule(parsed);
      setPrediction(result);
      setProgressMsg(null);
      setPhase(0);
      queryClient.invalidateQueries({ queryKey: ["molecules"] });
      queryClient.invalidateQueries({ queryKey: ["predictions"] });
      toast.success("Analysis complete");
    },
    onError: (err: Error) => {
      setProgressMsg(null);
      setPhase(0);
      setError(err.message || "The analysis could not be completed.");
    },
  });

  const uploadCsv = useMutation({
    mutationFn: async (file: File) => {
      const { projectId } = await ensureModelReady((message) => setProgressMsg(message));
      setProgressMsg(null);
      return moleculesApi.uploadCsv(projectId, file);
    },
    onSuccess: (result) => {
      toast.success(`Imported ${result.created_count} molecules`);
      queryClient.invalidateQueries({ queryKey: ["molecules"] });
    },
    onError: (err: Error) => {
      setProgressMsg(null);
      toast.error(err.message);
    },
  });

  const out = prediction?.outputs_json;
  const uncertainty = prediction?.uncertainty_json;
  const domain = prediction?.applicability_domain_json;
  const pk = prediction?.pk_factors_json;
  const biomoe = prediction?.biomoe_weights_json;

  return (
    <div className="space-y-6">
      <StudioPageHeader
        eyebrow="Field station 01 / Molecular inputs"
        title="Molecular Analysis"
        description="Understand how a molecule behaves using AI-powered absorption and bioavailability predictions."
      />

      <div className="bench-grid">
        <div className="bench-input min-w-0">
          {/* Step 1 */}
          <Panel>
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-5 py-4">
              <div className="flex items-center gap-2.5">
                <span className="flex size-6 items-center justify-center rounded-full bg-brand text-[12px] font-semibold text-white">
                  1
                </span>
                <div>
                  <h2 className="text-[14px] font-semibold tracking-[-0.01em] text-ink">
                    Enter a molecule
                  </h2>
                  <p className="text-[12px] text-ink-soft">
                    Paste a SMILES string or start from an example.
                  </p>
                </div>
              </div>
              <select aria-label="Example compound" className="bench-select" value={EXAMPLES.find(e=>e.smiles===smiles)?.name??""} onChange={e=>{const example=EXAMPLES.find(x=>x.name===e.target.value);if(example){setSmiles(example.smiles);setName(example.name);setError(null);}}}>
                <option value="" disabled>Examples</option>{EXAMPLES.map(e=><option key={e.name}>{e.name}</option>)}
              </select>
            </div>

            <div className="space-y-4 p-5">
              <div className="grid gap-4 ">
                <div className="space-y-1.5">
                  <FieldLabel htmlFor="smiles" hint={<Term tip="SMILES is a compact text notation that describes a molecule's atoms and bonds.">What is SMILES?</Term>}>
                    SMILES structure
                  </FieldLabel>
                  <textarea
                    id="smiles"
                    value={smiles}
                    onChange={(event) => {
                      setSmiles(event.target.value);
                      setName("");
                      setError(null);
                    }}
                    rows={2}
                    spellCheck={false}
                    placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O"
                    className="w-full resize-none rounded-xl border border-border bg-card px-3.5 py-3 font-mono text-[12.5px] leading-relaxed text-ink outline-none transition-shadow placeholder:text-ink-faint focus:border-brand/40 focus:bg-surface focus:ring-4 focus:ring-brand/[0.08]"
                  />
                  <p className="text-[12px] text-ink-faint">
                    Salts are removed automatically and the structure is standardized before prediction.
                  </p>
                </div>

                <div className="space-y-3">
                  <div className="space-y-1.5">
                    <FieldLabel htmlFor="molecule-name" hint="optional">
                      Display name
                    </FieldLabel>
                    <input
                      id="molecule-name"
                      value={name}
                      onChange={(event) => setName(event.target.value)}
                      placeholder="e.g. Aspirin"
                      className="h-10 w-full rounded-xl border border-border bg-card px-3.5 text-[12.5px] text-ink outline-none transition-shadow placeholder:text-ink-faint focus:border-brand/40 focus:bg-surface focus:ring-4 focus:ring-brand/[0.08]"
                    />
                  </div>

                </div>
              </div>

              {recent.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 text-[12px] text-ink-faint">
                  <span className="font-medium text-ink-soft">Recent</span>
                  {recent.slice(0, 4).map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => {
                        setSmiles(item.standardized_smiles);
                        setName(item.name || item.inchikey.slice(0, 10));
                      }}
                      className="rounded-full border border-border bg-surface px-2 py-0.5 font-mono text-[12px] text-ink-soft transition-colors hover:text-ink"
                    >
                      {item.name || item.standardized_smiles.slice(0, 16)}
                    </button>
                  ))}
                </div>
              )}

              {error && <InlineError message={error} onRetry={() => analyze.mutate()} />}

              {/* Advanced options */}
              <div className="rounded-xl border border-border bg-card">
                <button
                  type="button"
                   onClick={() => setOptionOverride({mode,open:!showAdvanced})}
                  aria-expanded={showAdvanced}
                  className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left"
                >
                  <span className="flex items-center gap-2 text-[12px] font-medium text-ink-soft">
                    <SlidersHorizontal className="size-3.5" />
                    Advanced inference options
                  </span>
                  <ChevronDown
                    className={cn(
                      "size-4 text-ink-faint transition-transform duration-300",
                      showAdvanced && "rotate-180",
                    )}
                  />
                </button>
                {showAdvanced && (
                  <div className="space-y-4 border-t border-border px-4 py-4">
                    <div>
                      <p className="mb-2 text-[12px] font-medium text-ink-soft">
                        Available modalities
                      </p>
                      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                        {MODALITY_LABELS.map((label, index) => (
                          <button
                            key={label}
                            type="button"
                            onClick={() => {
                              const next = [...modalities] as [boolean, boolean, boolean, boolean];
                              next[index] = !next[index];
                              setModalities(next);
                            }}
                            aria-pressed={modalities[index]}
                            className={cn(
                              "flex items-center justify-between rounded-lg border px-2.5 py-1.5 text-[12px] transition-colors",
                              modalities[index]
                                ? "border-brand/25 bg-brand/[0.06] text-ink"
                                : "border-border bg-surface text-ink-faint",
                            )}
                          >
                            {label}
                            <span
                              className={cn(
                                "flex size-3.5 items-center justify-center rounded-full border",
                                modalities[index]
                                  ? "border-brand bg-primary text-white"
                                  : "border-border",
                              )}
                            >
                              {modalities[index] && <Check className="size-2" />}
                            </span>
                          </button>
                        ))}
                      </div>
                    </div>

                    <label className="text-sm">Requested conformers <select className="bench-select" value={count} onChange={e=>setCount(Number(e.target.value))}>{[1,3,5].map(n=><option key={n}>{n}</option>)}</select></label>
                    <div className="grid gap-3 sm:grid-cols-2">
                      {[
                        ["Dose (norm)", doseNorm, setDoseNorm],
                        ["Solubility enhancer", solEnhancer, setSolEnhancer],
                        ["Gastric pH (norm)", gastricPh, setGastricPh],
                        ["Transit time (norm)", transitTime, setTransitTime],
                        ["Hepatic Qh (norm)", hepaticQh, setHepaticQh],
                      ].map(([label, value, setter]) => (
                        <label key={String(label)} className="block space-y-1.5">
                          <span className="flex items-center justify-between text-[12px] text-ink-soft">
                            {label as string}
                            <span className="font-mono tabular-nums">
                              {Number(value).toFixed(1)}
                            </span>
                          </span>
                          <input
                            type="range"
                            min={-2}
                            max={2}
                            step={0.1}
                            value={value as number}
                            onChange={(event) =>
                              (setter as (n: number) => void)(Number(event.target.value))
                            }
                            className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-muted accent-[#ab92ff]"
                            aria-label={label as string}
                          />
                        </label>
                      ))}
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border pt-3">
                      <p className="text-[12px] text-ink-faint">
                        Physiological parameters shift the mechanistic PK decomposition.
                      </p>
                      <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-border bg-surface px-2.5 py-1.5 text-[12px] font-medium text-ink-soft transition-colors hover:text-ink">
                        <Upload className="size-3" />
                        Import CSV batch
                        <input
                          type="file"
                          accept=".csv"
                          className="hidden"
                          onChange={(event) => {
                            const file = event.target.files?.[0];
                            if (file) uploadCsv.mutate(file);
                          }}
                        />
                      </label>
                    </div>
                  </div>
                )}
              </div>

              <div className="flex flex-col gap-3 border-t border-border pt-4 sm:flex-row sm:items-center sm:justify-between">
                <div className="flex items-center gap-2 text-[12px] text-ink-soft">
                  <span className="flex size-6 items-center justify-center rounded-full bg-brand/[0.09] text-[12px] font-semibold text-brand">
                    2
                  </span>
                  {progressMsg ?? "Run the analysis to predict absorption, bioavailability, and reliability."}
                </div>
                <button
                  type="button"
                  onClick={() => analyze.mutate()}
                  disabled={analyze.isPending || !smiles.trim()}
                  className="btn-primary group h-11 disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {analyze.isPending ? (
                    <Loader2 className="size-4 animate-spin" />
                  ) : (
                    <Sparkles className="size-4" />
                  )}
                  {analyze.isPending ? "Analyzing…" : "Run Molecular Analysis"}
                </button>
              </div>
            </div>
          </Panel>

        </div>
        <aside className="bench-view"><StructurePane smiles={smiles} count={count} name={name} prediction={prediction} standardized={molecule?.standardized_smiles}/></aside>
        <div className="bench-results min-w-0 space-y-4">
          {/* Step 2 — processing */}
          {analyze.isPending && (
            <Panel className="overflow-hidden">
              <div className="border-b border-border px-5 py-4">
                <h2 className="flex items-center gap-2 text-[14px] font-semibold text-ink">
                  <Loader2 className="size-4 animate-spin text-brand" />
                  AI analysis in progress
                </h2>
                <p role="status" className="mt-0.5 text-sm text-ink-soft">{progressMsg}</p>
              </div>
              <div className="space-y-3 p-5">
                {[
                  "Prepare workspace & active model",
                  "Standardize structure & conformers",
                  "Fuse modalities & route experts",
                ].map((label, index) => (
                  <div key={label} className="flex items-center gap-3 text-[12px]">
                    <span
                      className={cn(
                        "flex size-5 items-center justify-center rounded-full border text-[12px]",
                        phase > index
                          ? "border-emerald-600/20 bg-emerald-500/10 text-emerald-300"
                          : phase === index
                            ? "border-brand/30 bg-brand/[0.08] text-brand"
                            : "border-border text-ink-faint",
                      )}
                    >
                      {phase > index ? <Check className="size-3" /> : index + 1}
                    </span>
                    <span className={phase >= index ? "text-ink" : "text-ink-faint"}>{label}</span>
                    {phase === index && <Loader2 className="ml-auto size-3.5 animate-spin text-brand" />}
                  </div>
                ))}
                <p className="pt-1 text-[12px] leading-relaxed text-ink-faint">
                  If this is the first analysis in a new workspace, the reference
                  dataset and model are prepared once. This may take a few minutes.
                </p>
              </div>
              <div className="grid gap-3 border-t border-border p-5 sm:grid-cols-2">
                {[0, 1, 2, 3].map((i) => (
                  <div key={i} className="h-24 animate-pulse rounded-xl bg-muted" />
                ))}
              </div>
            </Panel>
          )}

          {/* Step 3 — results */}
          {!analyze.isPending && prediction && out && molecule && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2.5">
                  <span className="flex size-6 items-center justify-center rounded-full bg-brand text-[12px] font-semibold text-white">
                    3
                  </span>
                  <div>
                    <h2 className="text-[15px] font-semibold tracking-[-0.01em] text-ink">
                      {molecule.name || molecule.molecular_formula || "Analyzed compound"}
                    </h2>
                    <p className="font-mono text-[12px] text-ink-faint">
                      {molecule.molecular_formula} · InChIKey {molecule.inchikey.slice(0, 14)}…
                      {activeModel ? ` · ${activeModel.name} v${activeModel.version} (${activeModel.stage})` : ""}
                      {uncertainty?.execution_device ? ` · ${uncertainty.execution_device.toUpperCase()}` : ""}
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => analyze.mutate()}
                  className="inline-flex items-center gap-1.5 rounded-full border border-border bg-surface px-3 py-1.5 text-[12px] font-medium text-ink-soft transition-colors hover:text-ink"
                >
                  <RotateCcw className="size-3" />
                  Re-run
                </button>
              </div>

              {activeModel && activeModel.stage !== "production" && (
                <div className="flex items-start gap-2.5 rounded-xl border border-amber-400/30 bg-amber-500/10 px-4 py-3 text-[12px] leading-relaxed text-amber-300">
                  <ShieldAlert className="mt-0.5 size-4 shrink-0" />
                  <span>
                    <strong className="font-semibold">Experimental model selected.</strong>{" "}
                    {activeModel.name} v{activeModel.version} is in <code>{activeModel.stage}</code> stage and is not validated for production screening.
                  </span>
                </div>
              )}

              {domain && (domain.should_abstain || domain.status === "out_of_domain") && (
                <div className="flex items-start gap-2.5 rounded-xl border border-amber-400/30 bg-amber-500/10 px-4 py-3 text-[12px] leading-relaxed text-amber-300">
                  <ShieldAlert className="mt-0.5 size-4 shrink-0" />
                  <span>
                    <strong className="font-semibold">Low model familiarity.</strong>{" "}
                    This structure differs substantially from the training chemistry
                    (nearest similarity {formatFixed(domain.max_tanimoto, 2, "—")}). Treat the
                    prediction with caution and validate experimentally.
                  </span>
                </div>
              )}

              <nav aria-label="Analysis results" className="viewer-tools">{["Overview","Molecular Properties","Pharmacokinetics","Explainability","Uncertainty","Expert Contributions"].map(t=><button key={t} aria-pressed={t===tab} onClick={()=>setTab(t)}>{t}</button>)}</nav>
              {tab==="Overview"&&<div className="grid gap-3 sm:grid-cols-2">
                {/* HIA */}
                <Panel className="p-5">
                  <div className="flex items-start justify-between gap-3">
                    <div className="text-[12px] text-ink-soft">
                      <Term tip="HIA: the predicted probability that the molecule is absorbed across the human intestinal lining.">
                        Human Intestinal Absorption
                      </Term>
                    </div>
                    <StatusPill tone={out.hia_binary === 1 ? "positive" : "warning"}>
                      {out.hia_binary === 1 ? "Likely absorbed" : "Limited absorption"}
                    </StatusPill>
                  </div>
                  <div className="mt-3 flex items-baseline gap-1">
                    {isFiniteNumber(out.hia_prob) ? (
                      <>
                        <span className="font-mono text-[38px] font-semibold tracking-[-0.03em] text-ink tabular-nums">
                          <CountUp value={out.hia_prob * 100} decimals={1} />
                        </span>
                        <span className="text-[15px] text-ink-soft">%</span>
                      </>
                    ) : (
                      <span className="font-mono text-[20px] font-semibold text-ink-soft">Unavailable</span>
                    )}
                  </div>
                  <p className="text-[12px] text-ink-faint">
                    {isFiniteNumber(out.hia_continuous_pct)
                      ? `Predicted probability (not measured % · est. continuous ${out.hia_continuous_pct.toFixed(1)}%).`
                      : "Predicted probability (not measured % · continuous % unavailable: binary labels only)."}
                  </p>
                  <Bar value={safeBarValue(out.hia_prob, 100)} className="mt-4 h-2" />
                  <div className="mt-4 space-y-1.5 border-t border-border pt-3">
                    <p className="text-[12px] leading-relaxed text-ink-soft">{interpretHIA(out)}</p>
                    {uncertainty && (
                      <p className="font-mono text-[12px] text-ink-faint">
                        {isFiniteNumber(uncertainty.epistemic_hia_std)
                          ? `Epistemic σ ±${(uncertainty.epistemic_hia_std * 100).toFixed(1)} pp`
                          : "Epistemic σ unavailable"}
                      </p>
                    )}
                  </div>
                </Panel>

                {/* HOB */}
                <Panel className="p-5">
                  <div className="flex items-start justify-between gap-3">
                    <div className="text-[12px] text-ink-soft">
                      <Term tip="HOB: predicted probability of reaching systemic circulation after oral dosing, expressed at 20% and 50% thresholds.">
                        Human Oral Bioavailability
                      </Term>
                    </div>
                    <StatusPill tone="brand">Ordinal consistent</StatusPill>
                  </div>
                  <div className="mt-4 space-y-4">
                    <div>
                      <div className="mb-1.5 flex items-baseline justify-between text-[12px]">
                        <span className="text-ink-soft">
                          P(bioavailability &gt; 20%) · {out.hob_20_binary === 1 ? "Pass" : "Below threshold"}
                        </span>
                        <span className="font-mono text-[13px] font-semibold text-ink tabular-nums">
                          {formatPercent(out.hob_20_prob, 1, "Unavailable")}
                        </span>
                      </div>
                      <Bar value={safeBarValue(out.hob_20_prob, 100)} />
                    </div>
                    <div>
                      <div className="mb-1.5 flex items-baseline justify-between text-[12px]">
                        <span className="text-ink-soft">
                          P(bioavailability &gt; 50%) · {out.hob_50_binary === 1 ? "Pass" : "Below threshold"}
                        </span>
                        <span className="font-mono text-[13px] font-semibold text-ink tabular-nums">
                          {formatPercent(out.hob_50_prob, 1, "Unavailable")}
                        </span>
                      </div>
                      <Bar value={safeBarValue(out.hob_50_prob, 100)} tone="science" />
                    </div>
                  </div>
                  <div className="mt-4 space-y-1.5 border-t border-border pt-3">
                    <p className="text-[12px] leading-relaxed text-ink-soft">
                      {interpretHOB(out)}
                    </p>
                    <p className="font-mono text-[12px] text-ink-faint">
                      {isFiniteNumber(out.hob_continuous_pct)
                        ? `Est. continuous HOB: ${out.hob_continuous_pct.toFixed(1)}% · `
                        : "Continuous HOB % unavailable (binary labels only) · "}
                      {uncertainty?.hob_conformal_interval?.available &&
                      isFiniteNumber(uncertainty.hob_conformal_interval.lower) &&
                      isFiniteNumber(uncertainty.hob_conformal_interval.upper)
                        ? `90% interval [${uncertainty.hob_conformal_interval.lower.toFixed(1)}%, ${uncertainty.hob_conformal_interval.upper.toFixed(1)}%]`
                        : "90% conformal interval unavailable"}
                    </p>
                  </div>
                </Panel>

                {/* Reliability */}
                <Panel className="p-5">
                  <div className="flex items-start justify-between gap-3">
                    <div className="text-[12px] text-ink-soft">
                      <Term tip="Combines applicability domain (familiarity to the model) with epistemic uncertainty (uncertainty from limited model knowledge).">
                        Prediction reliability
                      </Term>
                    </div>
                    {domain?.status === "in_domain" ? (
                      <StatusPill tone="positive">
                        <ShieldCheck className="size-3" />
                        In domain
                      </StatusPill>
                    ) : (
                      <StatusPill tone="warning">
                        <ShieldAlert className="size-3" />
                        {domain?.status === "warning_boundary" ? "Boundary" : "Out of domain"}
                      </StatusPill>
                    )}
                  </div>
                  <p className="mt-4 text-[16px] font-semibold tracking-[-0.02em] text-ink">
                    {domain?.status === "in_domain"
                      ? "High familiarity"
                      : domain?.status === "warning_boundary"
                        ? "Moderate familiarity"
                        : "Low familiarity"}
                  </p>
                  <p className="mt-1 text-[12px] leading-relaxed text-ink-soft">
                    The molecule is compared with training chemistry using
                    fingerprints and embeddings. Lower familiarity means the model is
                    extrapolating.
                  </p>
                  <div className="mt-4 grid grid-cols-2 gap-3 border-t border-border pt-3">
                    <div>
                      <p className="text-[12px] text-ink-faint">Nearest similarity</p>
                      <p className="font-mono text-[14px] font-semibold text-ink tabular-nums">
                        {formatFixed(domain?.max_tanimoto, 3, "—")}
                      </p>
                    </div>
                    <div>
                      <p className="text-[12px] text-ink-faint">Epistemic HOB σ</p>
                      <p className="font-mono text-[14px] font-semibold text-ink tabular-nums">
                        {formatFixed(uncertainty?.epistemic_hob_std, 2, "Unavailable")}
                      </p>
                    </div>
                  </div>
                </Panel>

              </div>}
              {tab!=="Overview" && <Panel className="p-5">
                  <div className="space-y-5">
                    {tab==="Molecular Properties"&&<div><p className="folio text-brand">Standardized structure</p><code className="my-3 block break-all text-sm">{molecule.standardized_smiles}</code>
                      <dl className="result-values">{[["Formula",molecule.molecular_formula],["Weight (Da)",formatFixed(molecule.molecular_weight, 2, "—")],["Rings",molecule.num_rings],["Aromatic rings",molecule.aromatic_rings],["Stereocenters",molecule.stereocenters_count],["SA score",formatFixed(molecule.sa_score, 2, "—")]].map(([label,value])=><div key={label}><dt>{label}</dt><dd>{value??"—"}</dd></div>)}</dl></div>}
                    {tab==="Explainability"&&<p className="text-sm">Select HIA attribution in the structure inspector to compute the atom-level explanation. <Link className="text-brand" href="/advanced">Advanced explanations ↗</Link></p>}
                    {tab==="Uncertainty"&&<div className="space-y-3"><h3>How reliable is this prediction?</h3><dl className="result-values">
                      <div><dt>HIA epistemic σ</dt><dd>{formatFixed(uncertainty?.epistemic_hia_std, 3, "Unavailable")}</dd></div>
                      <div><dt>HIA aleatoric σ</dt><dd>{formatFixed(uncertainty?.aleatoric_hia_std, 3, "Unavailable (untrained)")}</dd></div>
                      <div><dt>HOB epistemic σ</dt><dd>{formatFixed(uncertainty?.epistemic_hob_std, 3, "Unavailable (binary labels only)")}</dd></div>
                      <div><dt>Applicability domain</dt><dd>{domain?.status ? domain.status.replaceAll("_"," ") : "Unavailable"}</dd></div>
                      <div><dt>HOB interval method</dt><dd>{uncertainty?.hob_conformal_interval?.method ?? "—"}</dd></div>
                      <div><dt>Probability calibration</dt><dd>{uncertainty?.calibration_applied ? "Temperature scaled" : "Uncalibrated raw output"}</dd></div>
                      <div><dt>Execution device</dt><dd>{uncertainty?.execution_device ?? "—"}</dd></div>
                    </dl>
                    {prediction.warnings_json && prediction.warnings_json.length > 0 && (
                      <ul className="space-y-1 rounded-xl border border-amber-400/25 bg-amber-500/[0.06] p-3 text-[12px] text-ink-soft">
                        {prediction.warnings_json.map((w) => <li key={w}>• {w}</li>)}
                      </ul>
                    )}</div>}
                    {pk && tab==="Pharmacokinetics" && (
                      <div>
                        <h3 className="text-[12px] font-semibold text-ink">
                          Mechanistic PK decomposition — F = Fa × Fg × Fh
                        </h3>
                        <p className="mt-1 text-[12px] leading-relaxed text-ink-faint">
                          {pk.disclaimer || "Latent decomposition unless directly supervised."}
                        </p>
                        <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
                          {[
                            ["Fa", "Gut absorbed", pk.fa],
                            ["Fg", "Gut escape", pk.fg],
                            ["Fh", "Hepatic escape", pk.fh],
                            ["F", "Systemic total", pk.f_total],
                          ].map(([symbol, label, value]) => (
                            <div key={String(symbol)} className="rounded-xl border border-border bg-card p-3">
                              <p className="font-mono text-[12px] text-ink-faint">
                                {symbol as string} · {label as string}
                              </p>
                              <p className="mt-0.5 font-mono text-[16px] font-semibold text-ink tabular-nums">
                                {formatFixed(value, 3, "Unavailable")}
                              </p>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    <div className="grid gap-6 md:grid-cols-2">
                      {biomoe && tab==="Expert Contributions" && (
                        <div>
                          <h3 className="text-[12px] font-semibold text-ink">
                            Biological expert routing
                          </h3>
                          <div className="mt-3 space-y-2.5">
                            {Object.entries(biomoe.utilization || {}).map(([key, value]) => (
                              <div key={key}>
                                <div className="flex items-center justify-between text-[12px]">
                                  <span className="flex items-center gap-1.5 capitalize text-ink-soft">
                                    {key.replaceAll("_", " ")}
                                    <span className="rounded bg-muted px-1 py-0.5 text-[12px] uppercase tracking-wide text-ink-faint">
                                      {biomoe.expert_validation_status?.[key] ? "Validated" : "Latent"}
                                    </span>
                                  </span>
                                  <span className="font-mono text-ink tabular-nums">
                                    {formatPercent(value, 1, "Unavailable")}
                                  </span>
                                </div>
                                <Bar value={safeBarValue(value, 100)} className="mt-1" />
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {prediction.modality_weights_json && tab==="Expert Contributions" && (
                        <div>
                          <h3 className="text-[12px] font-semibold text-ink">
                            Modality attention weights
                          </h3>
                          <div className="mt-3 space-y-2.5">
                            {Object.entries(prediction.modality_weights_json).map(([key, value]) => (
                              <div key={key}>
                                <div className="flex items-center justify-between text-[12px]">
                                  <span className="capitalize text-ink-soft">{key.replaceAll("_", " ")}</span>
                                  <span className="font-mono text-ink tabular-nums">
                                    {formatPercent(value, 1, "Unavailable")}
                                  </span>
                                </div>
                                <Bar value={safeBarValue(value, 100)} tone="science" className="mt-1" />
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
              </Panel>}

              {/* Next steps */}
              <div className="flex flex-col gap-3 rounded-2xl border border-border bg-surface px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
                <p className="text-[12px] text-ink-soft">
                  <span className="font-medium text-ink">Next:</span> optimise the
                  structure or ask the research assistant for an evidence-linked
                  interpretation.
                </p>
                <div className="flex shrink-0 gap-2">
                  <Link href="/optimization" className="btn-glass h-9 px-3.5 text-[12px]">
                    Optimize
                  </Link>
                  <Link href="/assistant" className="btn-primary h-9 px-3.5 text-[12px]">
                    Ask assistant
                    <ArrowRight className="size-3" />
                  </Link>
                </div>
              </div>
            </div>
          )}

          {!analyze.isPending && !prediction && (
            <div className="rounded-2xl border border-dashed border-border bg-surface px-6 py-12 text-center">
              <p className="text-[13px] font-medium text-ink">Your results will appear here</p>
              <p className="mx-auto mt-1 max-w-sm text-[12px] leading-relaxed text-ink-soft">
                Choose an example or paste a SMILES structure, then run the
                analysis. Results include absorption, bioavailability,
                reliability, and key properties.
              </p>
            </div>
          )}
        </div>

      </div>
    </div>
  );
}
