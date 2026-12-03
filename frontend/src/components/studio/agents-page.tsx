"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight, Bot, Loader2 } from "lucide-react";
import { agentsApi } from "@/lib/api";
import { useWorkspace } from "@/lib/auth-context";
import {
  AgentRunPanel,
  agentStatusLabel,
  agentStatusTone,
} from "@/components/studio/agent-components";
import {
  EmptyState,
  Panel,
  StatusPill,
  StudioPageHeader,
} from "@/components/studio/primitives";
import { cn } from "@/lib/utils";

const PIPELINE = [
  "Molecular Intelligence",
  "Research",
  "Prediction",
  "Biological Reasoning",
  "Scientific Critic",
  "Molecular Design",
  "Experiment Planning",
  "Learning",
  "Scientific Report",
];

export function AgentsPage() {
  const { activeProjectId } = useWorkspace();
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);

  const runsQuery = useQuery({
    queryKey: ["agent-runs", activeProjectId],
    queryFn: () => agentsApi.listRuns(activeProjectId!),
    enabled: !!activeProjectId,
    refetchInterval: 5000,
  });

  const runs = useMemo(
    () =>
      [...(runsQuery.data ?? [])].sort(
        (a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime(),
      ),
    [runsQuery.data],
  );

  const activeRunId =
    selectedRunId === "" ? null : (selectedRunId ?? runs[0]?.id ?? null);

  const activeRun = runs.find((run) => run.id === activeRunId) ?? null;
  const currentNode = (activeRun?.current_node ?? "").toLowerCase().replaceAll("_", " ");

  return (
    <div className="space-y-6">
      <StudioPageHeader
        eyebrow="Field station 05 / Workflow monitor"
        title="Research Agents"
        description="Specialised agents plan, predict, reason, critique, design, and report automatically. Review completed evidence and results at any time."
        actions={
          <Link href="/assistant" className="btn-primary h-9 px-4 text-[12px]">
            Start a run
            <ArrowRight className="size-3.5" />
          </Link>
        }
      />

      {/* pipeline */}
      <Panel className="p-4 sm:p-5">
        <h2 className="text-[12px] font-semibold uppercase tracking-[0.14em] text-ink-faint">
          Workflow
        </h2>
        <div className="workflow-track">
          {PIPELINE.map((step, index) => {
            const isActive =
              !!currentNode &&
              step.toLowerCase().includes(currentNode.split(" ")[0] ?? "__") &&
              activeRun?.status !== "completed";
            const isComplete = activeRun?.status === "completed";
            return (
              <React.Fragment key={step}>
                <span
                  className={cn(
                    "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-[12px] font-medium transition-colors",
                    isActive
                      ? "border-brand/30 bg-brand/[0.08] text-brand"
                      : isComplete
                        ? "border-emerald-600/15 bg-emerald-500/10 text-emerald-300"
                        : "border-border bg-surface text-ink-soft",
                  )}
                >
                  <span className="font-mono text-[12px] opacity-60">
                    {String(index + 1).padStart(2, "0")}
                  </span>
                  {step}
                  {isActive && <Loader2 className="size-2.5 animate-spin" />}
                </span>
                {index < PIPELINE.length - 1 && (
                  <span className="self-center text-[12px] text-ink-faint" aria-hidden="true">
                    →
                  </span>
                )}
              </React.Fragment>
            );
          })}
        </div>
        <p className="mt-3 text-[12px] leading-relaxed text-ink-faint">
          Autonomous mode compiles the report when its evidence, prediction, critic,
          and experiment-planning stages complete.
        </p>
      </Panel>

      <div className="grid gap-5 xl:grid-cols-[300px_minmax(0,1fr)]">
        {/* run list */}
        <Panel className="h-fit">
          <div className="border-b border-border px-4 py-3">
            <h2 className="text-[12px] font-semibold uppercase tracking-[0.14em] text-ink-faint">
              Agent runs
            </h2>
          </div>
          <div className="max-h-[620px] overflow-y-auto p-2">
            {runsQuery.isLoading && (
              <p className="flex items-center gap-2 px-2 py-4 text-[12px] text-ink-faint">
                <Loader2 className="size-3 animate-spin" /> Loading runs…
              </p>
            )}
            {!runsQuery.isLoading && runs.length === 0 && (
              <p className="px-2 py-4 text-[12px] leading-relaxed text-ink-faint">
                No agent runs yet. Start one from the Research Assistant.
              </p>
            )}
            {runs.map((run) => (
              <button
                key={run.id}
                type="button"
                onClick={() => setSelectedRunId(run.id)}
                className={cn(
                  "w-full rounded-xl px-3 py-2.5 text-left transition-colors",
                  run.id === activeRunId ? "bg-brand/[0.06]" : "hover:bg-muted",
                )}
              >
                <div className="flex items-center justify-between gap-2">
                  <StatusPill tone={agentStatusTone(run.status)}>
                    {agentStatusLabel(run.status)}
                  </StatusPill>
                  <span className="font-mono text-[12px] text-ink-faint">
                    {run.id.slice(0, 6)}
                  </span>
                </div>
                <p className="mt-1.5 line-clamp-2 text-[12px] leading-relaxed text-ink-soft">
                  {run.goal}
                </p>
                <p className="mt-1 text-[12px] text-ink-faint">
                  {new Date(run.created_at).toLocaleString()}
                </p>
              </button>
            ))}
          </div>
        </Panel>

        <div className="min-w-0">
          {activeRunId ? (
            <AgentRunPanel runId={activeRunId} onNewRun={() => setSelectedRunId("")} />
          ) : (
            <EmptyState
              icon={<Bot className="size-5" />}
              title="Select an agent run"
               description="Choose a run to inspect its autonomous timeline, evidence, citations, and scientific report."
              action={
                <Link href="/assistant" className="btn-primary h-9 px-4 text-[12px]">
                  Start a research run
                  <ArrowRight className="size-3.5" />
                </Link>
              }
            />
          )}
        </div>
      </div>
    </div>
  );
}
