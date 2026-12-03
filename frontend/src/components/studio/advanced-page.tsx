"use client";

import React, { useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  Activity,
  BadgeCheck,
  Beaker,
  BrainCircuit,
  FlaskConical,
  GitCompareArrows,
  Loader2,
  Network,
  Sigma,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import {
  activeLearningApi,
  explainabilityApi,
  moleculesApi,
  predictionsApi,
  trainingApi,
  type ExplanationResponse,
  type ModelArtifactResponse,
} from "@/lib/api";
import { useWorkspace } from "@/lib/auth-context";
import { formatFixed, formatPercent, isFiniteNumber, safeBarValue } from "@/lib/format";
import {
  Bar,
  EmptyState,
  FieldLabel,
  InlineError,
  LoadingBlock,
  Panel,
  StatusPill,
  StudioPageHeader,
} from "@/components/studio/primitives";
import { cn } from "@/lib/utils";

type Tab = "models" | "mechanism" | "explainability" | "learning";

const TABS: Array<{ id: Tab; label: string; icon: typeof Activity }> = [
  { id: "models", label: "Models", icon: BrainCircuit },
  { id: "mechanism", label: "Mechanism", icon: Activity },
  { id: "explainability", label: "Explainability", icon: GitCompareArrows },
  { id: "learning", label: "Active learning", icon: FlaskConical },
];

function flattenMetrics(input: Record<string, unknown>, prefix = ""): Array<[string, number]> {
  const rows: Array<[string, number]> = [];
  Object.entries(input ?? {}).forEach(([key, value]) => {
    const label = prefix ? `${prefix}.${key}` : key;
    if (typeof value === "number" && Number.isFinite(value)) {
      rows.push([label, value]);
    } else if (value && typeof value === "object" && !Array.isArray(value)) {
      rows.push(...flattenMetrics(value as Record<string, unknown>, label));
    }
  });
  return rows;
}

function ModelCard({
  model,
  isActive,
  onSelect,
}: {
  model: ModelArtifactResponse;
  isActive: boolean;
  onSelect: () => void;
}) {
  const metrics = useMemo(() => flattenMetrics(model.metrics_json ?? {}).slice(0, 8), [model]);
  return (
    <Panel className={cn("p-4", isActive && "border-brand/40")}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <p className="text-[12.5px] font-semibold text-ink">{model.name}</p>
          <p className="mt-0.5 font-mono text-[12px] text-ink-faint">
            v{model.version} · {model.architecture_type}
          </p>
        </div>
        <StatusPill
          tone={
            model.stage === "production"
              ? "positive"
              : model.stage === "staging"
                ? "brand"
                : "neutral"
          }
        >
          {model.stage}
        </StatusPill>
      </div>
      <div className="mt-3 grid grid-cols-2 gap-x-3 gap-y-2 border-t border-border pt-3">
        {metrics.length === 0 && (
          <p className="col-span-2 text-[12px] text-ink-faint">No metrics recorded yet.</p>
        )}
        {metrics.map(([label, value]) => (
          <div key={label}>
            <p className="truncate text-[12px] capitalize text-ink-faint" title={label}>
              {label.replaceAll("_", " ")}
            </p>
            <p className="font-mono text-[12px] font-medium text-ink tabular-nums">
              {isFiniteNumber(value) ? (Math.abs(value) < 1 ? value.toFixed(3) : value.toFixed(2)) : "—"}
            </p>
          </div>
        ))}
      </div>
      <div className="mt-3 flex items-center justify-between gap-2 text-[12px] text-ink-faint">
        <span>{model.is_validated ? "Validated artifact" : "Unvalidated artifact"}</span>
        <button
          type="button"
          onClick={onSelect}
          disabled={isActive}
          className={cn(
            "rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors",
            isActive
              ? "border-brand/30 bg-brand/10 text-brand"
              : "border-border bg-surface text-ink-soft hover:text-ink",
          )}
        >
          {isActive ? "Active" : model.stage === "production" ? "Use production" : "Select (experimental)"}
        </button>
      </div>
    </Panel>
  );
}

function ShapChart({ rows }: { rows: ExplanationResponse["shap_values_json"] }) {
  const cleaned = rows
    .map((row) => ({
      label: row.feature ?? "feature",
      value: typeof row.shap_value === "number" ? row.shap_value : (row.value ?? 0),
    }))
    .filter((row) => Number.isFinite(row.value))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, 10);

  if (cleaned.length === 0) {
    return <p className="text-[12px] text-ink-faint">No SHAP values were returned.</p>;
  }

  const max = Math.max(...cleaned.map((row) => Math.abs(row.value)), 0.0001);

  return (
    <div className="space-y-2">
      {cleaned.map((row) => {
        const width = (Math.abs(row.value) / max) * 45;
        const positive = row.value >= 0;
        return (
          <div key={row.label} className="flex items-center gap-2 text-[12px]">
            <span className="w-32 shrink-0 truncate text-right text-ink-soft" title={row.label}>
              {row.label}
            </span>
            <div className="relative flex h-4 flex-1 items-center">
              <span className="absolute left-1/2 h-full w-px bg-muted" />
              <span
                className={cn(
                  "absolute h-2 rounded-full",
                  positive
                    ? "left-1/2 bg-gradient-to-r from-brand to-primary"
                    : "right-1/2 bg-gradient-to-l from-brand to-brand",
                )}
                style={{ width: `${width}%` }}
              />
            </div>
            <span className="w-14 text-right font-mono text-[12px] text-ink-faint tabular-nums">
              {formatFixed(row.value, 3, "—")}
            </span>
          </div>
        );
      })}
      <div className="flex justify-between pl-32 pr-16 text-[12px] text-ink-faint">
        <span>decreases probability</span>
        <span>increases probability</span>
      </div>
    </div>
  );
}

export function AdvancedPage() {
  const { activeProjectId, activeModelId, setActiveModelId, isManualNonProductionModel, models } = useWorkspace();
  const [tab, setTab] = useState<Tab>("models");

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

  const experimentsQuery = useQuery({
    queryKey: ["experiments", activeProjectId],
    queryFn: () => trainingApi.listExperiments(activeProjectId!),
    enabled: !!activeProjectId,
  });

  return (
    <div className="space-y-6">
      <StudioPageHeader
        eyebrow="Field station 08 / Model laboratory"
        title="Advanced Research"
        description="Model artifacts, expert routing, mechanistic pharmacokinetics, uncertainty, explainability, and active learning — in one technical workspace."
        actions={
          <StatusPill tone="neutral">
            For experienced researchers
          </StatusPill>
        }
      />

      <nav aria-label="Research instruments" className="lab-tabs">
        {TABS.map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setTab(item.id)}
            className={cn(
              "inline-flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-2 text-[12px] font-medium transition-colors",
              tab === item.id
                ? "bg-surface text-ink shadow-[0_1px_2px_rgba(0,0,0,0.05)]"
                : "text-ink-soft hover:text-ink",
            )}
            aria-current={tab === item.id ? "page" : undefined}
          >
            <item.icon className="size-3.5" />
            {item.label}
          </button>
        ))}
      </nav>

      {tab === "models" && (
        <div className="space-y-4">
          {isManualNonProductionModel && (
            <div className="rounded-xl border border-amber-400/30 bg-amber-500/10 px-4 py-3 text-[12px] text-amber-300">
              Non-production model intentionally selected for this session. Predictions are unvalidated; switch back to the production model before screening decisions.
            </div>
          )}
          {models.length === 0 ? (
            <EmptyState
              icon={<BrainCircuit className="size-5" />}
              title="No model artifacts yet"
              description="Run a molecular analysis to provision the reference model, or train a model through the backend training API."
            />
          ) : (
            <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
              {models.map((model) => (
                <ModelCard
                  key={model.id}
                  model={model}
                  isActive={model.id === activeModelId}
                  onSelect={() => {
                    const isProd = model.stage === "production";
                    setActiveModelId(model.id, !isProd);
                    if (!isProd) {
                      toast.warning(`Switched to ${model.stage} model ${model.name} v${model.version} for this session.`);
                    } else {
                      toast.success(`Active model set to ${model.name} v${model.version}.`);
                    }
                  }}
                />
              ))}
            </div>
          )}

          <Panel>
            <div className="border-b border-border px-5 py-3.5">
              <h2 className="text-[12.5px] font-semibold text-ink">Experiment history</h2>
              <p className="mt-0.5 text-[12px] text-ink-soft">
                Training, baseline, ablation, and HPO runs recorded for this project.
              </p>
            </div>
            <div className="p-4">
              {experimentsQuery.isLoading && <LoadingBlock label="Loading experiments" />}
              {!experimentsQuery.isLoading && (experimentsQuery.data ?? []).length === 0 && (
                <p className="py-6 text-center text-[12px] text-ink-faint">No experiments recorded.</p>
              )}
              <div className="space-y-1.5">
                {(experimentsQuery.data ?? []).map((experiment) => (
                  <div
                    key={experiment.id}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border px-3 py-2"
                  >
                    <div>
                      <p className="text-[12px] font-medium capitalize text-ink">
                        {experiment.run_type.replaceAll("_", " ")}
                      </p>
                      <p className="font-mono text-[12px] text-ink-faint">
                        {new Date(experiment.created_at).toLocaleString()}
                      </p>
                    </div>
                    <StatusPill
                      tone={
                        experiment.status === "completed"
                          ? "positive"
                          : experiment.status === "failed"
                            ? "danger"
                            : "brand"
                      }
                    >
                      {experiment.status}
                    </StatusPill>
                  </div>
                ))}
              </div>
            </div>
          </Panel>
        </div>
      )}

      {tab === "mechanism" && (
        <MechanismTab
          predictions={predictionsQuery.data ?? []}
          molecules={moleculesQuery.data ?? []}
          loading={predictionsQuery.isLoading}
        />
      )}

      {tab === "explainability" && (
        <ExplainabilityTab
          molecules={moleculesQuery.data ?? []}
          defaultModelId={activeModelId}
          models={models}
        />
      )}

      {tab === "learning" && (
        <ActiveLearningTab
          molecules={moleculesQuery.data ?? []}
          models={models}
          activeModelId={activeModelId}
        />
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/*  Mechanism                                                          */
/* ------------------------------------------------------------------ */

function MechanismTab({
  predictions,
  molecules,
  loading,
}: {
  predictions: Awaited<ReturnType<typeof predictionsApi.list>>;
  molecules: Awaited<ReturnType<typeof moleculesApi.list>>;
  loading: boolean;
}) {
  const latest = predictions[0];
  const molecule = molecules.find((item) => item.id === latest?.molecule_id);

  if (loading) return <LoadingBlock label="Loading mechanistic data" />;
  if (!latest) {
    return (
      <EmptyState
        icon={<Activity className="size-5" />}
        title="No prediction to inspect"
        description="Run a molecular analysis first — the latest prediction supplies the mechanistic PK, expert routing, and uncertainty data shown here."
      />
    );
  }

  const pk = latest.pk_factors_json;
  const uncertainty = latest.uncertainty_json;
  const domain = latest.applicability_domain_json;
  const biomoe = latest.biomoe_weights_json;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="text-[12px] font-medium text-ink">
            Latest prediction · {molecule?.name || molecule?.standardized_smiles.slice(0, 24) || "molecule"}
          </p>
          <p className="text-[12px] text-ink-faint">
            {new Date(latest.created_at).toLocaleString()}
          </p>
        </div>
        <StatusPill tone={domain?.status === "in_domain" ? "positive" : "warning"}>
          {(domain?.status ?? "unknown").replaceAll("_", " ")}
        </StatusPill>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Panel className="p-5">
          <h2 className="flex items-center gap-2 text-[12.5px] font-semibold text-ink">
            <BadgeCheck className="size-4 text-brand" />
            Mechanistic pharmacokinetics
          </h2>
          <p className="mt-1 text-[12px] leading-relaxed text-ink-faint">{pk?.disclaimer}</p>
          <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
            {[
              ["Fa", "Gut absorbed", pk?.fa],
              ["Fg", "Gut escape", pk?.fg],
              ["Fh", "Hepatic escape", pk?.fh],
              ["F", "Systemic total", pk?.f_total],
            ].map(([symbol, label, value]) => (
              <div key={String(symbol)} className="rounded-xl border border-border bg-card p-2.5">
                <p className="font-mono text-[12px] text-ink-faint">
                  {symbol as string} · {label as string}
                </p>
                <p className="mt-0.5 font-mono text-[14px] font-semibold text-ink tabular-nums">
                  {formatFixed(value, 3, "—")}
                </p>
              </div>
            ))}
          </div>
          <p className="mt-3 text-[12px] text-ink-faint">
            Identity enforced: F = Fa × Fg × Fh
          </p>
        </Panel>

        <Panel className="p-5">
          <h2 className="flex items-center gap-2 text-[12.5px] font-semibold text-ink">
            <Sigma className="size-4 text-science" />
            Uncertainty
          </h2>
          <div className="mt-4 space-y-3">
            <div className="grid grid-cols-2 gap-3">
              <div>
                <p className="text-[12px] text-ink-faint">Epistemic HIA σ</p>
                <p className="font-mono text-[13px] font-semibold text-ink tabular-nums">
                  {formatFixed(uncertainty?.epistemic_hia_std, 4, "Unavailable")}
                </p>
              </div>
              <div>
                <p className="text-[12px] text-ink-faint">Epistemic HOB σ</p>
                <p className="font-mono text-[13px] font-semibold text-ink tabular-nums">
                  {formatFixed(uncertainty?.epistemic_hob_std, 3, "Unavailable")}
                </p>
              </div>
              <div>
                <p className="text-[12px] text-ink-faint">Aleatoric HIA σ</p>
                <p className="font-mono text-[13px] font-semibold text-ink tabular-nums">
                  {formatFixed(uncertainty?.aleatoric_hia_std, 4, "Unavailable")}
                </p>
              </div>
              <div>
                <p className="text-[12px] text-ink-faint">Aleatoric HOB σ</p>
                <p className="font-mono text-[13px] font-semibold text-ink tabular-nums">
                  {formatFixed(uncertainty?.aleatoric_hob_std, 3, "Unavailable")}
                </p>
              </div>
            </div>
            <div className="rounded-xl border border-border bg-card p-3">
              <p className="text-[12px] text-ink-faint">
                90% conformal interval · {uncertainty?.hob_conformal_interval?.method ?? "split conformal"}
              </p>
              <p className="mt-0.5 font-mono text-[13px] font-semibold text-ink tabular-nums">
                {uncertainty?.hob_conformal_interval?.available &&
                isFiniteNumber(uncertainty.hob_conformal_interval.lower) &&
                isFiniteNumber(uncertainty.hob_conformal_interval.upper)
                  ? `${uncertainty.hob_conformal_interval.lower.toFixed(1)}% – ${uncertainty.hob_conformal_interval.upper.toFixed(1)}%`
                  : "Unavailable"}
              </p>
            </div>
            <div className="flex items-center justify-between text-[12px] text-ink-soft">
              <span>HIA conformal set</span>
              <span className="font-mono">
                {uncertainty?.hia_conformal_set?.prediction_set?.join(", ") ?? "—"}
                {uncertainty?.hia_conformal_set?.is_ambiguous ? " · ambiguous" : ""}
              </span>
            </div>
          </div>
        </Panel>

        <Panel className="p-5">
          <h2 className="flex items-center gap-2 text-[12.5px] font-semibold text-ink">
            <Network className="size-4 text-brand" />
            Biological expert routing
          </h2>
          <div className="mt-4 space-y-2.5">
            {Object.entries(biomoe?.utilization ?? {}).map(([key, value]) => (
              <div key={key}>
                <div className="flex items-center justify-between text-[12px]">
                  <span className="flex items-center gap-1.5 capitalize text-ink-soft">
                    {key.replaceAll("_", " ")}
                    <span className="rounded bg-muted px-1 py-0.5 text-[12px] uppercase tracking-wide text-ink-faint">
                      {biomoe?.expert_validation_status?.[key] ? "Validated" : "Latent"}
                    </span>
                  </span>
                  <span className="font-mono text-ink tabular-nums">
                    {formatPercent(value, 1, "Unavailable")}
                  </span>
                </div>
                <Bar value={safeBarValue(value, 100)} className="mt-1" />
              </div>
            ))}
            {Object.keys(biomoe?.utilization ?? {}).length === 0 && (
              <p className="text-[12px] text-ink-faint">No expert routing data recorded.</p>
            )}
          </div>
        </Panel>

        <Panel className="p-5">
          <h2 className="flex items-center gap-2 text-[12.5px] font-semibold text-ink">
            <TrendingUp className="size-4 text-science" />
            Modality weights &amp; domain
          </h2>
          <div className="mt-4 space-y-2.5">
            {Object.entries(latest.modality_weights_json ?? {}).map(([key, value]) => (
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
          <div className="mt-4 grid grid-cols-2 gap-3 border-t border-border pt-3">
            <div>
              <p className="text-[12px] text-ink-faint">Max Tanimoto</p>
              <p className="font-mono text-[12px] font-semibold text-ink tabular-nums">
                {formatFixed(domain?.max_tanimoto, 3, "—")}
              </p>
            </div>
            <div>
              <p className="text-[12px] text-ink-faint">OOD score</p>
              <p className="font-mono text-[12px] font-semibold text-ink tabular-nums">
                {formatFixed(domain?.ood_score, 3, "—")}
              </p>
            </div>
          </div>
          {domain?.warnings && domain.warnings.length > 0 && (
            <ul className="mt-3 space-y-1">
              {domain.warnings.map((warning, index) => (
                <li key={index} className="text-[12px] text-amber-300">
                  • {warning}
                </li>
              ))}
            </ul>
          )}
        </Panel>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/*  Explainability                                                     */
/* ------------------------------------------------------------------ */

function ExplainabilityTab({
  molecules,
  models,
  defaultModelId,
}: {
  molecules: Awaited<ReturnType<typeof moleculesApi.list>>;
  models: ModelArtifactResponse[];
  defaultModelId: string | null;
}) {
  const { activeProjectId } = useWorkspace();
  const [moleculeId, setMoleculeId] = useState("");
  const [modelId, setModelId] = useState(defaultModelId ?? "");
  const [result, setResult] = useState<ExplanationResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const explain = useMutation({
    mutationFn: () => {
      if (!activeProjectId) throw new Error("No active project.");
      const effectiveMolecule = moleculeId || molecules[0]?.id;
      const effectiveModel = modelId || models[0]?.id;
      if (!effectiveMolecule) throw new Error("Run an analysis first so a molecule exists.");
      if (!effectiveModel) throw new Error("No model artifact available.");
      return explainabilityApi.explain({
        project_id: activeProjectId,
        model_id: effectiveModel,
        molecule_id: effectiveMolecule,
        include_shap: true,
        include_counterfactuals: true,
      });
    },
    onSuccess: (data) => {
      setResult(data);
      setError(null);
    },
    onError: (err: Error) => setError(err.message),
  });

  const title = molecules.find((item) => item.id === moleculeId);

  return (
    <div className="space-y-4">
      <Panel className="p-5">
        <h2 className="flex items-center gap-2 text-[12.5px] font-semibold text-ink">
          <GitCompareArrows className="size-4 text-brand" />
          Generate an explanation
        </h2>
        <div className="mt-4 grid gap-3 sm:grid-cols-[1fr_1fr_auto]">
          <div className="space-y-1.5">
            <FieldLabel htmlFor="explain-molecule">Molecule</FieldLabel>
            <select
              id="explain-molecule"
              value={moleculeId}
              onChange={(event) => setMoleculeId(event.target.value)}
              className="h-10 w-full rounded-xl border border-border bg-card px-3 text-[12px] text-ink outline-none focus:border-brand/40"
            >
              <option value="">Most recent molecule</option>
              {molecules.map((molecule) => (
                <option key={molecule.id} value={molecule.id}>
                  {molecule.name || molecule.standardized_smiles.slice(0, 30)}
                </option>
              ))}
            </select>
          </div>
          <div className="space-y-1.5">
            <FieldLabel htmlFor="explain-model">Model</FieldLabel>
            <select
              id="explain-model"
              value={modelId}
              onChange={(event) => setModelId(event.target.value)}
              className="h-10 w-full rounded-xl border border-border bg-card px-3 text-[12px] text-ink outline-none focus:border-brand/40"
            >
              <option value="">Active model</option>
              {models.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.name} · {model.stage}
                </option>
              ))}
            </select>
          </div>
          <button
            type="button"
            onClick={() => explain.mutate()}
            disabled={explain.isPending}
            className="btn-primary mt-auto h-10 px-4 text-[12px] disabled:opacity-60"
          >
            {explain.isPending ? <Loader2 className="size-3.5 animate-spin" /> : <Sparkles className="size-3.5" />}
            Explain
          </button>
        </div>
        {error && <div className="mt-3"><InlineError message={error} onRetry={() => explain.mutate()} /></div>}
      </Panel>

      {explain.isPending && <LoadingBlock label="Computing attributions and counterfactuals" />}

      {!explain.isPending && !result && (
        <EmptyState
          icon={<GitCompareArrows className="size-5" />}
          title="No explanation generated"
          description="Choose a molecule and model, then generate atom-level attributions, SHAP values, substructure contributions, and structural counterfactuals."
        />
      )}

      {!explain.isPending && result && (
        <div className="grid gap-4 lg:grid-cols-2">
          {result.atom_attributions_json.length > 0 && (
            <Panel className="p-5">
              <h3 className="text-[12px] font-semibold text-ink">Atom-level attribution</h3>
              <p className="mt-0.5 text-[12px] text-ink-soft">
                {title?.name || "Selected molecule"} · model contribution by atom
              </p>
              <div className="mt-4 max-h-64 overflow-auto">
                <table className="w-full text-left text-sm">
                  <thead><tr><th>Atom index</th><th>Element</th><th>Attribution</th></tr></thead>
                  <tbody>{result.atom_attributions_json.map((atom,index)=><tr key={index} className="border-t">
                    <td>{atom.atom_idx ?? "—"}</td><td>{atom.symbol ?? "—"}</td>
                    <td className="py-1 font-mono">{formatFixed(atom.raw_attribution ?? atom.attribution ?? atom.score, 4, "—")}</td>
                  </tr>)}</tbody>
                </table>
              </div>
              <p className="mt-3 text-[12px] text-ink-faint">
                Atom salience is a model association, not a causal mechanism.
              </p>
            </Panel>
          )}

          <Panel className="p-5">
            <h3 className="text-[12px] font-semibold text-ink">Feature attributions (SHAP)</h3>
            <p className="mb-4 mt-0.5 text-[12px] text-ink-soft">
              Statistical associations with the predicted target.
            </p>
            <ShapChart rows={result.shap_values_json} />
          </Panel>

          <Panel className="p-5">
            <h3 className="text-[12px] font-semibold text-ink">Substructure contributions</h3>
            <div className="mt-3 space-y-2">
              {result.substructure_attributions_json.length === 0 && (
                <p className="text-[12px] text-ink-faint">No substructure attributions returned.</p>
              )}
              {result.substructure_attributions_json.slice(0, 8).map((row, index) => {
                const subAttr = row.mean_importance ?? row.attribution;
                return (
                <div
                  key={index}
                  className="flex items-center justify-between gap-3 rounded-lg border border-border px-3 py-2"
                >
                  <span className="truncate font-mono text-[12px] text-ink-soft">
                    {row.substructure_smiles || row.smiles || row.smarts || row.label || "substructure"}
                  </span>
                  <span
                    className={cn(
                      "font-mono text-[12px] tabular-nums",
                      isFiniteNumber(subAttr) && subAttr < 0 ? "text-science" : "text-brand",
                    )}
                  >
                    {formatFixed(subAttr, 3, "—")}
                  </span>
                </div>
                );
              })}
            </div>
          </Panel>

          <Panel className="p-5">
            <h3 className="text-[12px] font-semibold text-ink">Structural counterfactuals</h3>
            <div className="mt-3 space-y-2">
              {result.counterfactuals_json.length === 0 && (
                <p className="text-[12px] text-ink-faint">No counterfactuals returned.</p>
              )}
              {result.counterfactuals_json.slice(0, 6).map((row, index) => (
                <div key={index} className="rounded-lg border border-border p-2.5">
                  <p className="truncate font-mono text-[12px] text-ink" title={row.smiles}>
                    {row.smiles || "candidate"}
                  </p>
                  <div className="mt-1 flex flex-wrap gap-2 text-[12px] text-ink-faint">
                    {row.transformation && <span>{row.transformation}</span>}
                    {isFiniteNumber(row.delta_hia_prob) && (
                      <span className="font-mono">ΔHIA {(row.delta_hia_prob * 100).toFixed(1)} pp</span>
                    )}
                    {isFiniteNumber(row.delta_hob_pct) ? (
                      <span className="font-mono">ΔHOB {row.delta_hob_pct.toFixed(1)} pp</span>
                    ) : (
                      isFiniteNumber(row.delta_hob_20_prob) && (
                        <span className="font-mono">ΔHOB&gt;20 {(row.delta_hob_20_prob * 100).toFixed(1)} pp</span>
                      )
                    )}
                  </div>
                </div>
              ))}
            </div>
          </Panel>
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/*  Active learning                                                    */
/* ------------------------------------------------------------------ */

function ActiveLearningTab({
  molecules,
  models,
  activeModelId,
}: {
  molecules: Awaited<ReturnType<typeof moleculesApi.list>>;
  models: ModelArtifactResponse[];
  activeModelId: string | null;
}) {
  const { activeProjectId } = useWorkspace();
  const [candidateText, setCandidateText] = useState("");
  const [topK, setTopK] = useState(5);
  const [proposal, setProposal] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [measureMolecule, setMeasureMolecule] = useState("");
  const [endpoint, setEndpoint] = useState("target_hia_binary");
  const [measuredValue, setMeasuredValue] = useState("1");
  const [units, setUnits] = useState("");
  const [measureMessage, setMeasureMessage] = useState<string | null>(null);

  const [champion, setChampion] = useState("");
  const [challenger, setChallenger] = useState("");
  const [comparison, setComparison] = useState<{ champion_value: number; challenger_value: number; delta: number; promote_recommended: boolean } | null>(null);

  const propose = useMutation({
    mutationFn: () => {
      if (!activeProjectId) throw new Error("No active project.");
      const modelId = activeModelId || models[0]?.id;
      if (!modelId) throw new Error("No model available.");
      const smiles = candidateText
        .split("\n")
        .map((line) => line.trim())
        .filter(Boolean);
      if (smiles.length === 0) throw new Error("Add at least one candidate SMILES.");
      return activeLearningApi.propose({
        project_id: activeProjectId,
        model_id: modelId,
        candidate_smiles: smiles,
        top_k: topK,
      });
    },
    onSuccess: (data) => {
      setProposal(data as unknown as Record<string, unknown>);
      setError(null);
    },
    onError: (err: Error) => setError(err.message),
  });

  const measure = useMutation({
    mutationFn: () => {
      if (!activeProjectId) throw new Error("No active project.");
      if (!measureMolecule) throw new Error("Select a molecule.");
      return activeLearningApi.submitMeasurement({
        project_id: activeProjectId,
        molecule_id: measureMolecule,
        endpoint_name: endpoint,
        measured_value: Number(measuredValue),
        units: units || undefined,
      });
    },
    onSuccess: () => {
      setMeasureMessage("Measurement recorded.");
      toast.success("Measurement recorded");
    },
    onError: (err: Error) => {
      setMeasureMessage(err.message);
      toast.error(err.message);
    },
  });

  const compare = useMutation({
    mutationFn: () => {
      if (!activeProjectId) throw new Error("No active project.");
      if (!champion || !challenger) throw new Error("Select both a champion and challenger model.");
      return activeLearningApi.compare({
        project_id: activeProjectId,
        champion_model_id: champion,
        challenger_model_id: challenger,
      });
    },
    onSuccess: (data) => setComparison(data),
    onError: (err: Error) => toast.error(err.message),
  });

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Panel className="p-5">
        <h2 className="flex items-center gap-2 text-[12.5px] font-semibold text-ink">
          <FlaskConical className="size-4 text-brand" />
          Propose an experiment batch
        </h2>
        <p className="mt-1 text-[12px] leading-relaxed text-ink-soft">
          Rank candidate structures by uncertainty and diversity to prioritise the
          most informative experiments.
        </p>
        <textarea
          value={candidateText}
          onChange={(event) => setCandidateText(event.target.value)}
          rows={5}
          spellCheck={false}
          placeholder={"One SMILES per line\nCC(=O)Oc1ccccc1C(=O)O\nCn1cnc2c1c(=O)n(C)c(=O)n2C"}
          className="mt-3 w-full resize-none rounded-xl border border-border bg-card px-3 py-2 font-mono text-[12px] text-ink outline-none placeholder:text-ink-faint focus:border-brand/40"
        />
        <div className="mt-3 flex items-center gap-3">
          <label className="flex items-center gap-2 text-[12px] text-ink-soft">
            Top K
            <input
              type="number"
              min={1}
              max={20}
              value={topK}
              onChange={(event) => setTopK(Number(event.target.value))}
              className="h-8 w-16 rounded-lg border border-border bg-surface px-2 text-[12px] text-ink outline-none"
            />
          </label>
          <button
            type="button"
            onClick={() => propose.mutate()}
            disabled={propose.isPending}
            className="btn-primary ml-auto h-9 px-3.5 text-[12px] disabled:opacity-60"
          >
            {propose.isPending && <Loader2 className="size-3 animate-spin" />}
            Propose
          </button>
        </div>
        {error && <div className="mt-3"><InlineError message={error} /></div>}
        {proposal && (
          <div className="mt-4 space-y-1.5 border-t border-border pt-3">
            {(proposal.candidates as Array<Record<string, unknown>>)?.map((candidate, index) => (
              <div key={index} className="flex items-center justify-between gap-2 rounded-lg bg-card px-2.5 py-1.5">
                <span className="truncate font-mono text-[12px] text-ink-soft">
                  {(candidate.smiles as string) || `Candidate ${index + 1}`}
                </span>
                <span className="shrink-0 font-mono text-[12px] text-ink-faint">
                  {formatFixed(candidate.score, 3, "")}
                </span>
              </div>
            ))}
          </div>
        )}
      </Panel>

      <Panel className="p-5">
        <h2 className="flex items-center gap-2 text-[12.5px] font-semibold text-ink">
          <Beaker className="size-4 text-brand" />
          Record a verified measurement
        </h2>
        <p className="mt-1 text-[12px] leading-relaxed text-ink-soft">
          Add a laboratory result to close the loop between prediction and
          experiment.
        </p>
        <div className="mt-3 space-y-2.5">
          <select
            value={measureMolecule}
            onChange={(event) => setMeasureMolecule(event.target.value)}
            className="h-9 w-full rounded-lg border border-border bg-card px-2.5 text-[12px] text-ink outline-none"
            aria-label="Measured molecule"
          >
            <option value="">Select molecule…</option>
            {molecules.map((molecule) => (
              <option key={molecule.id} value={molecule.id}>
                {molecule.name || molecule.standardized_smiles.slice(0, 26)}
              </option>
            ))}
          </select>
          <div className="grid grid-cols-2 gap-2">
            <select
              value={endpoint}
              onChange={(event) => setEndpoint(event.target.value)}
              className="h-9 rounded-lg border border-border bg-card px-2.5 text-[12px] text-ink outline-none"
              aria-label="Endpoint"
            >
              {["target_hia_binary", "target_hob_continuous", "solubility_logs", "permeability_logpapp", "pgp_inhibition"].map((name) => (
                <option key={name} value={name}>{name}</option>
              ))}
            </select>
            <input
              value={measuredValue}
              onChange={(event) => setMeasuredValue(event.target.value)}
              inputMode="decimal"
              className="h-9 rounded-lg border border-border bg-card px-2.5 text-[12px] text-ink outline-none"
              aria-label="Measured value"
            />
          </div>
          <input
            value={units}
            onChange={(event) => setUnits(event.target.value)}
            placeholder="Units (optional)"
            className="h-9 w-full rounded-lg border border-border bg-card px-2.5 text-[12px] text-ink outline-none placeholder:text-ink-faint"
          />
          <button
            type="button"
            onClick={() => measure.mutate()}
            disabled={measure.isPending}
            className="btn-glass h-9 w-full px-3 text-[12px] disabled:opacity-60"
          >
            {measure.isPending && <Loader2 className="size-3 animate-spin" />}
            Record measurement
          </button>
          {measureMessage && <p className="text-[12px] text-ink-soft">{measureMessage}</p>}
        </div>
      </Panel>

      <Panel className="p-5 lg:col-span-2">
        <h2 className="flex items-center gap-2 text-[12.5px] font-semibold text-ink">
          <GitCompareArrows className="size-4 text-science" />
          Champion vs challenger
        </h2>
        <div className="mt-3 flex flex-col gap-2 sm:flex-row sm:items-center">
          <select
            value={champion}
            onChange={(event) => setChampion(event.target.value)}
            className="h-9 flex-1 rounded-lg border border-border bg-card px-2.5 text-[12px] text-ink outline-none"
            aria-label="Champion model"
          >
            <option value="">Champion model…</option>
            {models.map((model) => (
              <option key={model.id} value={model.id}>{model.name} · {model.stage}</option>
            ))}
          </select>
          <span className="text-center text-[12px] text-ink-faint">vs</span>
          <select
            value={challenger}
            onChange={(event) => setChallenger(event.target.value)}
            className="h-9 flex-1 rounded-lg border border-border bg-card px-2.5 text-[12px] text-ink outline-none"
            aria-label="Challenger model"
          >
            <option value="">Challenger model…</option>
            {models.map((model) => (
              <option key={model.id} value={model.id}>{model.name} · {model.stage}</option>
            ))}
          </select>
          <button
            type="button"
            onClick={() => compare.mutate()}
            disabled={compare.isPending}
            className="h-9 shrink-0 rounded-full bg-primary px-4 text-[12px] font-medium text-white disabled:opacity-60"
          >
            Compare
          </button>
        </div>
        {comparison && (
          <div className="mt-4 grid gap-3 sm:grid-cols-3">
            <div className="rounded-xl border border-border bg-card p-3">
              <p className="text-[12px] text-ink-faint">Champion</p>
              <p className="font-mono text-[15px] font-semibold text-ink tabular-nums">
                {formatFixed(comparison.champion_value, 4, "—")}
              </p>
            </div>
            <div className="rounded-xl border border-border bg-card p-3">
              <p className="text-[12px] text-ink-faint">Challenger</p>
              <p className="font-mono text-[15px] font-semibold text-ink tabular-nums">
                {formatFixed(comparison.challenger_value, 4, "—")}
              </p>
            </div>
            <div className="rounded-xl border border-border bg-card p-3">
              <p className="text-[12px] text-ink-faint">Delta</p>
              <p className="flex items-center gap-2 font-mono text-[15px] font-semibold text-ink tabular-nums">
                {formatFixed(comparison.delta, 4, "—")}
                {comparison.promote_recommended && <StatusPill tone="positive">Promote</StatusPill>}
              </p>
            </div>
          </div>
        )}
      </Panel>
    </div>
  );
}
