"use client";

import React, { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  ArrowUp,
  Atom,
  Bot,
  CheckCircle2,
  CircleDashed,
  FlaskConical,
  History,
  Loader2,
  Orbit,
  Sparkles,
  WandSparkles,
} from "lucide-react";
import { agentsApi, type AgentRunResponse } from "@/lib/api";
import { useWorkspace } from "@/lib/auth-context";
import {
  AgentTimeline,
  MarkdownReport,
  agentStatusLabel,
  agentStatusTone,
} from "@/components/studio/agent-components";
import {
  EmptyState,
  InlineError,
  Panel,
  StatusPill,
  StudioPageHeader,
} from "@/components/studio/primitives";
import { cn } from "@/lib/utils";

const DEFAULT_SMILES = "CC(=O)Oc1ccccc1C(=O)O";

const PROMPTS = [
  {
    label: "Oral exposure",
    goal: "Assess oral exposure potential, key limitations, and the most useful next ADME experiments.",
    design: false,
  },
  {
    label: "Risk review",
    goal: "Review absorption, permeability, metabolism signals, uncertainty, and applicability-domain risks.",
    design: false,
  },
  {
    label: "Design ideas",
    goal: "Assess oral exposure and generate research-only optimization candidates with validation priorities.",
    design: true,
  },
];

const PIPELINE = [
  ["Molecular profile", Atom],
  ["Evidence retrieval", Orbit],
  ["ADME prediction", Sparkles],
  ["Scientific critique", CircleDashed],
  ["Experiment plan", FlaskConical],
  ["Final report", CheckCircle2],
] as const;

type JsonRecord = Record<string, unknown>;

function record(value: unknown): JsonRecord {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as JsonRecord)
    : {};
}

function numberText(value: unknown, digits = 2) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(digits)
    : "—";
}

function GroundedAnswer({ run }: { run: AgentRunResponse }) {
  const analysis = run.analysis_json;
  const outputs = record(analysis?.outputs);
  const domain = record(analysis?.applicability_domain);
  const plan = record(analysis?.experiment_plan);
  const assays = Array.isArray(plan.recommended_assays)
    ? plan.recommended_assays.filter((item): item is string => typeof item === "string")
    : [];

  if (Object.keys(outputs).length === 0) {
    return (
      <p className="flex items-start gap-2 text-[13px] leading-relaxed text-ink-soft">
        <Loader2 className="mt-0.5 size-3.5 shrink-0 animate-spin text-brand" />
        The autonomous workflow is building a molecular profile and running the
        evidence-backed analysis.
      </p>
    );
  }

  const shouldAbstain = domain.should_abstain === true;
  return (
    <div className="rounded-xl border border-brand/20 bg-brand/[0.05] p-3.5">
      <p className="text-[13px] leading-relaxed text-ink">
        <span className="font-semibold">Autonomous result.</span>{" "}
        Predicted HIA probability is <span className="font-mono">{numberText(outputs.hia_prob, 4)}</span>;
        HOB &gt;20% probability is <span className="font-mono">{numberText(outputs.hob_20_prob, 4)}</span>;
        {outputs.hob_continuous_pct != null ? (
          <> and the continuous HOB estimate is <span className="font-mono">{numberText(outputs.hob_continuous_pct)}%</span>.</>
        ) : (
          <> continuous HOB % is unavailable (F &gt;= 20% binary labels only).</>
        )}
      </p>
      <p className="mt-2 text-[12px] leading-relaxed text-ink-soft">
        {shouldAbstain
          ? "The compound is outside the model applicability domain; treat these as screening signals and prioritize experimental verification."
          : `Applicability-domain status: ${String(domain.status ?? "unknown").replaceAll("_", " ")}.`}
        {assays[0] ? ` First recommended validation: ${assays[0]}` : ""}
      </p>
    </div>
  );
}

function ResultReadout({ analysis }: { analysis: JsonRecord | null | undefined }) {
  const outputs = record(analysis?.outputs);
  if (Object.keys(outputs).length === 0) return null;
  const uncertainty = record(analysis?.uncertainty);
  const interval = record(analysis?.hob_confidence_interval);
  const domain = record(analysis?.applicability_domain);
  const critic = record(analysis?.critic_findings);
  const model = record(analysis?.model);
  const caveats = Object.values(record(model.caveats)).filter(Boolean);

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-2">
        {[
          ["HIA probability", numberText(outputs.hia_prob, 4)],
          ["HOB >20 probability", numberText(outputs.hob_20_prob, 4)],
          ["HOB estimate", outputs.hob_continuous_pct != null ? `${numberText(outputs.hob_continuous_pct)}%` : "Unavailable"],
          ["HIA uncertainty", numberText(uncertainty.epistemic_hia_std, 4)],
        ].map(([label, value]) => (
          <div key={label} className="rounded-lg border border-border bg-surface px-3 py-2.5">
            <p className="text-[10px] uppercase tracking-[0.12em] text-ink-faint">{label}</p>
            <p className="mt-1 font-mono text-[13px] font-semibold text-ink">{value}</p>
          </div>
        ))}
      </div>

      <div className="rounded-lg border border-border bg-surface px-3 py-2.5 text-[12px] leading-relaxed text-ink-soft">
        <p>
          Domain: <span className="font-medium text-ink">{String(domain.status ?? "unknown").replaceAll("_", " ")}</span>
          {" · "}Critic: <span className="font-medium text-ink">{String(critic.overall_status ?? "pending").replaceAll("_", " ")}</span>
        </p>
        <p className="mt-1">
          HOB interval:{" "}
          <span className="font-mono text-ink">
            {interval.available && interval.lower != null && interval.upper != null
              ? `${numberText(interval.lower)}–${numberText(interval.upper)}%`
              : "Unavailable"}
          </span>
        </p>
      </div>

      {caveats.map((caveat) => (
        <p key={String(caveat)} className="rounded-lg border border-amber-400/25 bg-amber-500/[0.07] px-3 py-2 text-[12px] leading-relaxed text-ink-soft">
          {String(caveat)}
        </p>
      ))}
    </div>
  );
}

function UnderstandingGuide({ analysis }: { analysis: JsonRecord | null | undefined }) {
  const outputs = record(analysis?.outputs);
  const domain = record(analysis?.applicability_domain);
  const uncertainty = record(analysis?.uncertainty);
  const critic = record(analysis?.critic_findings);
  const hia = typeof outputs.hia_prob === "number" ? outputs.hia_prob : null;
  const hob = typeof outputs.hob_continuous_pct === "number" ? outputs.hob_continuous_pct : null;
  const hiaUncertainty =
    typeof uncertainty.epistemic_hia_std === "number" ? uncertainty.epistemic_hia_std : null;
  const outOfDomain = domain.should_abstain === true;

  return (
    <Panel className="p-4">
      <div className="flex items-center gap-2">
        <Sparkles className="size-3.5 text-science" />
        <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-ink-faint">
          How to read this result
        </p>
      </div>
      {Object.keys(outputs).length > 0 ? (
        <p className="mt-3 text-[12.5px] leading-relaxed text-ink-soft">
          {hia === null
            ? "The prediction is still being prepared."
            : `The model estimates a ${Math.round(hia * 100)}% HIA probability. This is a screening likelihood of intestinal absorption, not a measured clinical outcome.`}
          {" "}
          {hob === null
            ? ""
            : `Its continuous HOB estimate is ${hob.toFixed(1)}%, which should be interpreted as a modelled oral-bioavailability signal rather than a patient-specific dose recommendation.`}
        </p>
      ) : (
        <p className="mt-3 text-[12.5px] leading-relaxed text-ink-soft">
          The copilot will translate each output into plain language as soon as the
          prediction and scientific audit finish.
        </p>
      )}
      <ul className="mt-3 space-y-2 text-[12px] leading-relaxed text-ink-soft">
        <li>
          <span className="font-medium text-ink">HIA</span> estimates the likelihood that
          a compound is absorbed through the intestine.
        </li>
        <li>
          <span className="font-medium text-ink">HOB</span> is an oral-bioavailability
          signal; it reflects the model’s estimate, not an experimental percentage.
        </li>
        <li>
          <span className="font-medium text-ink">Uncertainty</span>
          {hiaUncertainty === null
            ? " quantifies how variable repeated model estimates are."
            : ` is ${hiaUncertainty.toFixed(4)} here; lower values indicate more stable model estimates, not proof of correctness.`}
        </li>
        <li>
          <span className="font-medium text-ink">Applicability domain</span>
          {outOfDomain
            ? " is outside the model’s familiar chemistry, so experimental checks should take priority."
            : ` is ${String(domain.status ?? "not yet assessed").replaceAll("_", " ")}, which indicates how similar this structure is to the training chemistry.`}
        </li>
        <li>
          <span className="font-medium text-ink">Scientific critic</span>
          {critic.overall_status
            ? ` reported “${String(critic.overall_status).replaceAll("_", " ")}”; review its notes and the experiment plan before acting on a result.`
            : " checks for domain, uncertainty, and consistency limitations."}
        </li>
      </ul>
    </Panel>
  );
}

export function AssistantPage() {
  const { activeProjectId, ensureModelReady } = useWorkspace();
  const queryClient = useQueryClient();
  const [goal, setGoal] = useState("");
  const [smiles, setSmiles] = useState(DEFAULT_SMILES);
  const [runDesign, setRunDesign] = useState(false);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const runsQuery = useQuery({
    queryKey: ["agent-runs", activeProjectId],
    queryFn: () => agentsApi.listRuns(activeProjectId!),
    enabled: !!activeProjectId,
    refetchInterval: 4000,
  });

  const runs = useMemo(
    () =>
      [...(runsQuery.data ?? [])].sort(
        (a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime(),
      ),
    [runsQuery.data],
  );
  const activeRunId = selectedRunId ?? runs[0]?.id ?? null;

  const activeRunQuery = useQuery({
    queryKey: ["agent-run", activeRunId],
    queryFn: () => agentsApi.getRun(activeRunId!),
    enabled: !!activeRunId,
    refetchInterval: 2500,
  });
  const activeRun = activeRunQuery.data;

  const createRun = useMutation({
    mutationFn: async () => {
      if (!goal.trim()) throw new Error("Describe the question you want investigated.");
      if (!smiles.trim()) throw new Error("Enter a molecule SMILES string.");
      setError(null);
      const { projectId, modelId } = await ensureModelReady();
      return agentsApi.createRun({
        project_id: projectId,
        model_id: modelId,
        smiles: smiles.trim(),
        goal: goal.trim(),
        require_human_approval: false,
        run_design_optimization: runDesign,
      });
    },
    onSuccess: (run) => {
      setSelectedRunId(run.id);
      setGoal("");
      queryClient.invalidateQueries({ queryKey: ["agent-runs"] });
      queryClient.invalidateQueries({ queryKey: ["agent-run", run.id] });
      toast.success("Autonomous analysis completed");
    },
    onError: (err: Error) => {
      setError(err.message);
      toast.error(err.message);
    },
  });

  const activeAnalysis = activeRun?.analysis_json;
  const activeModel = record(activeAnalysis?.model);
  const evidence = record(activeAnalysis?.evidence);

  return (
    <div className="space-y-5">
      <StudioPageHeader
        eyebrow="Autonomous research / 06"
        title="Research Copilot"
        description="Ask a molecular research question. The copilot runs the complete evidence, prediction, critique, and reporting workflow automatically."
        actions={
          <StatusPill tone="positive">
            <CheckCircle2 className="size-3" />
            Fully autonomous
          </StatusPill>
        }
      />

      <Panel className="relative overflow-hidden border-brand/20 bg-[radial-gradient(circle_at_82%_10%,rgba(103,217,255,.18),transparent_28%),linear-gradient(135deg,rgba(118,84,235,.2),rgba(16,17,30,.92)_52%)] p-5 sm:p-6">
        <div className="relative grid gap-6 lg:grid-cols-[minmax(0,1fr)_290px] lg:items-end">
          <div>
            <p className="folio text-brand">Agentic ADME intelligence</p>
            <h2 className="mt-3 max-w-2xl text-[clamp(1.65rem,3vw,2.6rem)] font-semibold tracking-[-0.045em] text-ink">
              From question to a reviewable scientific result.
            </h2>
            <p className="mt-3 max-w-2xl text-[13px] leading-relaxed text-ink-soft">
              Every run standardizes the structure, retrieves available evidence, evaluates the selected production model, audits uncertainty, and delivers a validation plan—without an approval stop.
            </p>
            <div className="mt-5 flex flex-wrap gap-2">
              {["Structure-aware", "Evidence-linked", "Uncertainty-audited", "Experiment-ready"].map((item) => (
                <span key={item} className="rounded-full border border-white/10 bg-black/15 px-3 py-1.5 text-[12px] text-ink-soft">
                  {item}
                </span>
              ))}
            </div>
          </div>
          <div className="relative mx-auto flex aspect-square w-full max-w-[230px] items-center justify-center">
            <div className="absolute inset-2 rounded-full border border-brand/30" />
            <div className="absolute inset-8 rounded-full border border-science/30 border-dashed animate-[spin_20s_linear_infinite]" />
            <div className="absolute inset-[30%] rounded-full bg-brand/20 blur-xl" />
            <div className="relative flex size-20 items-center justify-center rounded-full border border-brand/30 bg-card/80 shadow-[0_0_45px_rgba(118,84,235,.35)]">
              <Bot className="size-8 text-brand" />
            </div>
          </div>
        </div>
      </Panel>

      <Panel className="overflow-hidden">
        <div className="border-b border-border px-5 py-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <WandSparkles className="size-4 text-science" />
              <h2 className="text-[13px] font-semibold text-ink">Start an autonomous investigation</h2>
            </div>
            <span className="text-[12px] text-ink-faint">No human approval required</span>
          </div>
        </div>
        <div className="p-4 sm:p-5">
          {error && <div className="mb-4"><InlineError message={error} /></div>}
          <textarea
            value={goal}
            onChange={(event) => setGoal(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) createRun.mutate();
            }}
            rows={2}
            placeholder="What should the copilot investigate about this molecule?"
            aria-label="Research goal"
            className="w-full resize-none bg-transparent text-[15px] leading-relaxed text-ink outline-none placeholder:text-ink-faint"
          />
          <div className="mt-3 flex flex-wrap gap-2">
            {PROMPTS.map((prompt) => (
              <button
                key={prompt.label}
                type="button"
                onClick={() => {
                  setGoal(prompt.goal);
                  setRunDesign(prompt.design);
                }}
                className="rounded-full border border-border bg-surface px-3 py-1.5 text-[12px] text-ink-soft transition-colors hover:border-brand/30 hover:text-ink"
              >
                {prompt.label}
              </button>
            ))}
          </div>
          <div className="mt-4 flex flex-col gap-3 border-t border-border pt-3 sm:flex-row sm:items-center">
            <label className="flex min-w-0 flex-1 items-center gap-2 rounded-xl border border-border bg-surface px-3 py-2">
              <Atom className="size-3.5 shrink-0 text-brand" />
              <input
                value={smiles}
                onChange={(event) => setSmiles(event.target.value)}
                spellCheck={false}
                aria-label="Molecule SMILES"
                className="min-w-0 flex-1 bg-transparent font-mono text-[12px] text-ink outline-none"
              />
            </label>
            <button
              type="button"
              onClick={() => setRunDesign((value) => !value)}
              aria-pressed={runDesign}
              className={cn(
                "h-10 rounded-xl border px-3 text-[12px] font-medium transition-colors",
                runDesign
                  ? "border-science/30 bg-science/[0.08] text-science"
                  : "border-border bg-surface text-ink-soft",
              )}
            >
              {runDesign ? "Design exploration on" : "Add design exploration"}
            </button>
            <button
              type="button"
              onClick={() => createRun.mutate()}
              disabled={createRun.isPending}
              className="btn-primary h-10 shrink-0 px-4 text-[12px]"
              aria-label="Run autonomous analysis"
            >
              {createRun.isPending ? <Loader2 className="size-3.5 animate-spin" /> : <ArrowUp className="size-3.5" />}
              Run analysis
            </button>
          </div>
        </div>
      </Panel>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_350px]">
        <Panel className="min-h-[550px] overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-5 py-3.5">
            <div className="flex items-center gap-2">
              <Bot className="size-4 text-brand" />
              <h2 className="text-[13px] font-semibold text-ink">Copilot conversation</h2>
            </div>
            {runs.length > 0 && (
              <label className="flex items-center gap-2 text-[12px] text-ink-faint">
                <History className="size-3.5" />
                <select
                  value={activeRunId ?? ""}
                  onChange={(event) => setSelectedRunId(event.target.value)}
                  aria-label="Select a previous research result"
                  className="max-w-[230px] rounded-lg border border-border bg-surface px-2 py-1.5 text-[12px] text-ink outline-none"
                >
                  {runs.map((run) => (
                    <option key={run.id} value={run.id}>{run.goal.slice(0, 44)}{run.goal.length > 44 ? "…" : ""}</option>
                  ))}
                </select>
              </label>
            )}
          </div>

          <div className="space-y-5 p-4 sm:p-6">
            {!activeRun && !activeRunQuery.isLoading && (
              <EmptyState
                icon={<Bot className="size-5" />}
                title="Your autonomous copilot is ready"
                description="Describe a research question, supply a valid SMILES structure, and receive a data-grounded ADME assessment automatically."
                className="border-0 bg-transparent"
              />
            )}

            {activeRun && (
              <>
                <div className="ml-auto max-w-[88%] rounded-2xl rounded-tr-sm bg-primary px-4 py-3 text-[13px] leading-relaxed text-white">
                  <p className="mb-1 text-[10px] font-medium uppercase tracking-[0.14em] text-white/65">Research request</p>
                  {activeRun.goal}
                </div>

                <div className="max-w-[96%] rounded-2xl rounded-tl-sm border border-border bg-card p-4 sm:p-5">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="flex size-7 items-center justify-center rounded-full bg-brand/[0.12] text-brand">
                        <Bot className="size-3.5" />
                      </span>
                      <div>
                        <p className="text-[12px] font-semibold text-ink">Autonomous research copilot</p>
                        <p className="text-[10px] text-ink-faint">Evidence and model outputs are shown directly</p>
                      </div>
                    </div>
                    <StatusPill tone={agentStatusTone(activeRun.status)}>
                      {activeRun.status === "completed" && <CheckCircle2 className="size-3" />}
                      {agentStatusLabel(activeRun.status)}
                    </StatusPill>
                  </div>

                  <GroundedAnswer run={activeRun} />
                  <div className="mt-4">
                    {activeRun.report_markdown ? (
                      <>
                        <p className="mb-2 text-[11px] font-semibold uppercase tracking-[0.14em] text-ink-faint">Complete scientific result</p>
                        <MarkdownReport markdown={activeRun.report_markdown} />
                      </>
                    ) : (
                      <ResultReadout analysis={activeRun.analysis_json} />
                    )}
                  </div>
                </div>
              </>
            )}
          </div>
        </Panel>

        <aside className="space-y-4">
          <Panel className="p-4">
            <div className="flex items-center justify-between gap-2">
              <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-ink-faint">Autonomous workflow</p>
              <span className="font-mono text-[10px] text-emerald-300">AUTO</span>
            </div>
            <ol className="mt-4 space-y-3">
              {PIPELINE.map(([label, Icon], index) => {
                const completed = activeRun?.status === "completed";
                return (
                  <li key={label} className="flex items-center gap-3">
                    <span className={cn(
                      "flex size-7 shrink-0 items-center justify-center rounded-full border",
                      completed ? "border-emerald-500/25 bg-emerald-500/10 text-emerald-300" : "border-border bg-surface text-ink-faint",
                    )}>
                      {completed ? <CheckCircle2 className="size-3.5" /> : <Icon className="size-3.5" />}
                    </span>
                    <span className="flex-1 text-[12px] text-ink-soft">{label}</span>
                    <span className="font-mono text-[10px] text-ink-faint">{String(index + 1).padStart(2, "0")}</span>
                  </li>
                );
              })}
            </ol>
          </Panel>

          {activeRun ? (
            <>
              <Panel className="p-4">
                <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-ink-faint">Run intelligence</p>
                <div className="mt-3">
                  <ResultReadout analysis={activeRun.analysis_json} />
                </div>
                <div className="mt-3 border-t border-border pt-3 text-[12px] text-ink-soft">
                  <p>Model: <span className="font-mono text-ink">{String(activeModel.version ?? "loading")}</span></p>
                  <p className="mt-1">Evidence paths: <span className="font-mono text-ink">{String(evidence.path_count ?? 0)}</span></p>
                </div>
              </Panel>
              <Panel className="p-4">
                <p className="mb-3 text-[11px] font-semibold uppercase tracking-[0.14em] text-ink-faint">Execution trace</p>
                <AgentTimeline run={activeRun} compact />
              </Panel>
            </>
          ) : (
            <Panel className="p-4 text-[12px] leading-relaxed text-ink-soft">
              The system automatically completes all scientific workflow stages. Results remain computational research outputs and require experimental validation.
            </Panel>
          )}
          <UnderstandingGuide analysis={activeRun?.analysis_json} />
        </aside>
      </div>
    </div>
  );
}
