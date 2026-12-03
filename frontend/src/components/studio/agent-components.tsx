"use client";

import React, { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  Check,
  CircleDot,
  Download,
  FileText,
  Loader2,
  ShieldQuestion,
  X,
} from "lucide-react";
import { agentsApi, type AgentRunResponse } from "@/lib/api";
import { Bar, InlineError, Panel, StatusPill } from "@/components/studio/primitives";
import { cn } from "@/lib/utils";

const TERMINAL = ["completed", "failed", "rejected", "cancelled"];

export function agentStatusTone(status: string) {
  if (status === "completed") return "positive" as const;
  if (status === "awaiting_approval") return "warning" as const;
  if (status === "failed" || status === "rejected") return "danger" as const;
  return "brand" as const;
}

export function agentStatusLabel(status: string) {
  return status.replaceAll("_", " ");
}

/* ------------------------------------------------------------------ */
/*  Live event stream (SSE)                                            */
/* ------------------------------------------------------------------ */

type TimelineEvent = { agent?: string; summary?: string; timestamp?: string };

function useAgentStream(runId: string | null) {
  const queryClient = useQueryClient();
  const [stream, setStream] = useState<{
    runId: string | null;
    events: TimelineEvent[];
  }>({ runId: null, events: [] });

  useEffect(() => {
    if (!runId) return;
    const controller = new AbortController();
    let active = true;

    agentsApi
      .streamWithFetch(
        runId,
        (event, data) => {
          if (!active) return;
          if (event === "timeline_step" && data && typeof data === "object") {
            const payload = data as TimelineEvent;
            setStream((current) => {
              const base = current.runId === runId ? current.events : [];
              const exists = base.some(
                (item) =>
                  item.agent === payload.agent &&
                  item.summary === payload.summary &&
                  item.timestamp === payload.timestamp,
              );
              return exists ? current : { runId, events: [...base, payload] };
            });
          }
          if (event === "status") {
            queryClient.invalidateQueries({ queryKey: ["agent-run", runId] });
            queryClient.invalidateQueries({ queryKey: ["agent-runs"] });
          }
        },
        controller.signal,
      )
      .catch(() => undefined);

    return () => {
      active = false;
      controller.abort();
    };
  }, [runId, queryClient]);

  const events = stream.runId === runId ? stream.events : [];
  return events;
}

/* ------------------------------------------------------------------ */
/*  Timeline                                                           */
/* ------------------------------------------------------------------ */

export function AgentTimeline({
  run,
  liveEvents,
  compact = false,
}: {
  run: AgentRunResponse;
  liveEvents?: TimelineEvent[];
  compact?: boolean;
}) {
  const events = useMemo(() => {
    const seen = new Set<string>();
    const merged: TimelineEvent[] = [];
    [...(run.timeline_json ?? []), ...(liveEvents ?? [])].forEach((event) => {
      const key = `${event.agent}-${event.summary}-${event.timestamp}`;
      if (!seen.has(key)) {
        seen.add(key);
        merged.push(event);
      }
    });
    return merged;
  }, [run.timeline_json, liveEvents]);

  if (events.length === 0) {
    return (
      <div className="flex items-center gap-2 px-1 py-3 text-[12px] text-ink-soft">
        <Loader2 className="size-3.5 animate-spin text-brand" />
        {run.current_node ? `Running ${run.current_node.replaceAll("_", " ")}…` : "Starting agent workflow…"}
      </div>
    );
  }

  return (
    <ol className="relative space-y-3">
      <span className="absolute left-[7px] top-2 bottom-2 w-px bg-muted" aria-hidden="true" />
      {events.map((event, index) => {
        const isLast = index === events.length - 1;
        return (
          <li key={`${event.agent}-${index}`} className="relative flex gap-3 pl-0">
            <span
              className={cn(
                "relative z-10 mt-1 flex size-[15px] shrink-0 items-center justify-center rounded-full border-2 border-white",
                isLast && !TERMINAL.includes(run.status)
                  ? "bg-brand"
                  : "bg-emerald-500/100",
              )}
            >
              {isLast && !TERMINAL.includes(run.status) ? (
                <span className="size-1.5 animate-pulse rounded-full bg-surface" />
              ) : (
                <Check className="size-2 text-white" />
              )}
            </span>
            <div className="min-w-0 flex-1 pb-1">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <p className="text-[12px] font-medium capitalize text-ink">
                  {(event.agent || "agent").replaceAll("_", " ")}
                </p>
                {event.timestamp && !compact && (
                  <p className="font-mono text-[12px] text-ink-faint">
                    {new Date(event.timestamp).toLocaleTimeString()}
                  </p>
                )}
              </div>
              {event.summary && (
                <p className="mt-0.5 text-[12px] leading-relaxed text-ink-soft">
                  {event.summary}
                </p>
              )}
            </div>
          </li>
        );
      })}
    </ol>
  );
}

/* ------------------------------------------------------------------ */
/*  Markdown report                                                    */
/* ------------------------------------------------------------------ */

function inline(text: string, keyPrefix: string) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, index) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return (
        <strong key={`${keyPrefix}-${index}`} className="font-semibold text-ink">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("`") && part.endsWith("`")) {
      return (
        <code key={`${keyPrefix}-${index}`} className="rounded bg-muted px-1 py-0.5 font-mono text-[0.9em]">
          {part.slice(1, -1)}
        </code>
      );
    }
    return <span key={`${keyPrefix}-${index}`}>{part}</span>;
  });
}

export function MarkdownReport({ markdown }: { markdown: string }) {
  const lines = markdown.split("\n");
  const blocks: Array<{ type: "heading" | "list" | "paragraph" | "code"; lines: string[] }> = [];

  for (let index = 0; index < lines.length;) {
    const line = lines[index];
    if (!line.trim()) {
      index += 1;
      continue;
    }
    if (line.startsWith("```")) {
      const codeLines = [line];
      index += 1;
      while (index < lines.length) {
        codeLines.push(lines[index]);
        if (lines[index].startsWith("```")) {
          index += 1;
          break;
        }
        index += 1;
      }
      blocks.push({ type: "code", lines: codeLines });
      continue;
    }
    if (line.startsWith("#")) {
      blocks.push({ type: "heading", lines: [line] });
      index += 1;
      continue;
    }
    if (/^\s*[-*]\s+/.test(line)) {
      const listLines: string[] = [];
      while (index < lines.length && /^\s*[-*]\s+/.test(lines[index])) {
        listLines.push(lines[index]);
        index += 1;
      }
      blocks.push({ type: "list", lines: listLines });
      continue;
    }
    const paragraphLines: string[] = [];
    while (
      index < lines.length &&
      lines[index].trim() &&
      !lines[index].startsWith("#") &&
      !lines[index].startsWith("```") &&
      !/^\s*[-*]\s+/.test(lines[index])
    ) {
      paragraphLines.push(lines[index]);
      index += 1;
    }
    blocks.push({ type: "paragraph", lines: paragraphLines });
  }

  return (
    <div className="space-y-3 text-[12px] leading-relaxed text-ink-soft">
      {blocks.map((block, blockIndex) => {
        if (block.type === "code") {
          return (
            <pre
              key={blockIndex}
              className="overflow-x-auto rounded-xl bg-secondary p-3 font-mono text-[12px] text-white/85"
            >
              {block.lines.slice(1, -1).join("\n")}
            </pre>
          );
        }
        if (block.type === "heading") {
          const level = block.lines[0].match(/^#+/)?.[0].length ?? 1;
          const content = block.lines[0].replace(/^#+\s*/, "");
          return (
            <p
              key={blockIndex}
              className={cn(
                "font-semibold tracking-[-0.01em] text-ink",
                level <= 2 ? "text-[14px]" : "text-[12.5px]",
              )}
            >
              {inline(content, `h-${blockIndex}`)}
            </p>
          );
        }
        if (block.type === "list") {
          return (
            <ul key={blockIndex} className="space-y-1">
              {block.lines.map((line, lineIndex) => (
                <li key={lineIndex} className="flex gap-2">
                  <span className="mt-1.5 size-1 shrink-0 rounded-full bg-ink-faint" />
                  <span>{inline(line.replace(/^\s*[-*]\s+/, ""), `li-${blockIndex}-${lineIndex}`)}</span>
                </li>
              ))}
            </ul>
          );
        }
        return (
          <p key={blockIndex}>{inline(block.lines.join(" "), `p-${blockIndex}`)}</p>
        );
      })}
    </div>
  );
}

export function downloadReport(run: AgentRunResponse) {
  if (!run.report_markdown) return;
  const blob = new Blob([run.report_markdown], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `pharmaintelligence-report-${run.id.slice(0, 8)}.md`;
  link.click();
  URL.revokeObjectURL(url);
}

/* ------------------------------------------------------------------ */
/*  Approval gate                                                      */
/* ------------------------------------------------------------------ */

export function ApprovalGate({ run }: { run: AgentRunResponse }) {
  const queryClient = useQueryClient();
  const [notes, setNotes] = useState("");

  const approval = useMutation({
    mutationFn: (approved: boolean) =>
      agentsApi.approve(run.id, { approved, notes: notes.trim() || undefined }),
    onSuccess: (_data, approved) => {
      toast.success(approved ? "Run approved — report compilation started" : "Run rejected");
      queryClient.invalidateQueries({ queryKey: ["agent-run", run.id] });
      queryClient.invalidateQueries({ queryKey: ["agent-runs"] });
    },
    onError: (error: Error) => toast.error(error.message),
  });

  const awaiting = run.status === "awaiting_approval";

  return (
    <div className={cn("rounded-xl border p-4", awaiting ? "border-amber-400/30 bg-amber-500/10" : "border-border bg-card")}>
      <div className="flex items-center gap-2">
        <ShieldQuestion className={cn("size-4", awaiting ? "text-amber-300" : "text-ink-faint")} />
        <p className="text-[12px] font-semibold text-ink">Human approval checkpoint</p>
        {run.approved_by && <StatusPill tone="positive">Approved</StatusPill>}
        {run.status === "rejected" && <StatusPill tone="danger">Rejected</StatusPill>}
      </div>
      {awaiting ? (
        <>
          <p className="mt-2 text-[12px] leading-relaxed text-ink-soft">
            The agent workflow is paused before compiling the final scientific
            report. Review the timeline, then approve or reject.
          </p>
          <textarea
            value={notes}
            onChange={(event) => setNotes(event.target.value)}
            rows={2}
            placeholder="Reviewer notes (optional)"
            className="mt-3 w-full resize-none rounded-lg border border-border bg-surface px-3 py-2 text-[12px] text-ink outline-none placeholder:text-ink-faint focus:border-brand/40"
          />
          <div className="mt-3 flex gap-2">
            <button
              type="button"
              onClick={() => approval.mutate(true)}
              disabled={approval.isPending}
              className="inline-flex h-8 items-center gap-1.5 rounded-full bg-primary px-3.5 text-[12px] font-medium text-white disabled:opacity-60"
            >
              {approval.isPending ? <Loader2 className="size-3 animate-spin" /> : <Check className="size-3" />}
              Approve &amp; compile report
            </button>
            <button
              type="button"
              onClick={() => approval.mutate(false)}
              disabled={approval.isPending}
              className="inline-flex h-8 items-center gap-1.5 rounded-full border border-border bg-surface px-3.5 text-[12px] font-medium text-ink-soft transition-colors hover:text-ink disabled:opacity-60"
            >
              <X className="size-3" />
              Reject
            </button>
          </div>
        </>
      ) : (
        <p className="mt-2 text-[12px] leading-relaxed text-ink-soft">
          {run.approved_by
            ? "This run was approved by a human reviewer before its report was compiled."
            : "No approval is required for the current stage, or the run has not reached the checkpoint yet."}
        </p>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/*  Full run panel                                                     */
/* ------------------------------------------------------------------ */

export function AgentRunPanel({
  runId,
  onNewRun,
  showReport = true,
}: {
  runId: string;
  onNewRun?: () => void;
  showReport?: boolean;
}) {
  const runQuery = useQuery({
    queryKey: ["agent-run", runId],
    queryFn: () => agentsApi.getRun(runId),
    refetchInterval: 3000,
  });

  const run = runQuery.data;
  const events = useAgentStream(runQuery.data?.id ?? null);

  if (runQuery.isLoading) {
    return (
      <Panel className="flex items-center justify-center gap-2 p-10 text-[12px] text-ink-soft">
        <Loader2 className="size-4 animate-spin text-brand" />
        Loading agent run…
      </Panel>
    );
  }

  if (runQuery.isError || !run) {
    return <InlineError message="Unable to load this agent run." onRetry={() => runQuery.refetch()} />;
  }

  return (
    <div className="space-y-4">
      <Panel className="p-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <StatusPill tone={agentStatusTone(run.status)}>
                <CircleDot className="size-2.5" />
                {agentStatusLabel(run.status)}
              </StatusPill>
              {!TERMINAL.includes(run.status) && events.length > 0 && (
                <span className="inline-flex items-center gap-1.5 text-[12px] text-emerald-300">
                  <span className="size-1.5 animate-pulse rounded-full bg-emerald-500/100" />
                  Live
                </span>
              )}
            </div>
            <p className="mt-2 line-clamp-3 text-[12.5px] leading-relaxed text-ink">
              {run.goal}
            </p>
            <p className="mt-1 font-mono text-[12px] text-ink-faint">
              Run {run.id.slice(0, 8)} · {new Date(run.created_at).toLocaleString()}
            </p>
          </div>
          {onNewRun && (
            <button
              type="button"
              onClick={onNewRun}
              className="shrink-0 rounded-full border border-border bg-surface px-3 py-1.5 text-[12px] font-medium text-ink-soft transition-colors hover:text-ink"
            >
              New run
            </button>
          )}
        </div>
        <div className="mt-3">
          <Bar
            value={
              run.status === "completed"
                ? 100
                : Math.min(92, 12 + (run.timeline_json?.length ?? 0) * 9)
            }
          />
        </div>
      </Panel>

      <Panel className="p-4">
        <h3 className="mb-3 text-[12px] font-semibold uppercase tracking-[0.14em] text-ink-faint">
          Execution timeline
        </h3>
        <AgentTimeline run={run} liveEvents={events} />
      </Panel>

      {(run.status === "awaiting_approval" || run.status === "rejected") && (
        <ApprovalGate run={run} />
      )}

      {(run.citations_json?.length ?? 0) > 0 && (
        <Panel className="p-4">
          <h3 className="mb-2 text-[12px] font-semibold uppercase tracking-[0.14em] text-ink-faint">
            Evidence &amp; citations
          </h3>
          <ul className="space-y-1.5">
            {run.citations_json.map((citation, index) => {
              const label =
                (citation.title as string) ||
                (citation.source as string) ||
                (citation.reference as string) ||
                JSON.stringify(citation);
              return (
                <li key={index} className="flex gap-2 text-[12px] leading-relaxed text-ink-soft">
                  <span className="mt-1.5 size-1 shrink-0 rounded-full bg-science" />
                  {label}
                </li>
              );
            })}
          </ul>
        </Panel>
      )}

      {showReport && run.report_markdown && (
        <Panel>
          <div className="flex items-center justify-between gap-3 border-b border-border px-4 py-3">
            <h3 className="flex items-center gap-2 text-[12px] font-semibold uppercase tracking-[0.14em] text-ink-faint">
              <FileText className="size-3.5" />
              Scientific report
            </h3>
            <button
              type="button"
              onClick={() => downloadReport(run)}
              className="inline-flex items-center gap-1.5 rounded-full border border-border bg-surface px-2.5 py-1 text-[12px] font-medium text-ink-soft transition-colors hover:text-ink"
            >
              <Download className="size-3" />
              Export .md
            </button>
          </div>
          <div className="p-4">
            <MarkdownReport markdown={run.report_markdown} />
          </div>
        </Panel>
      )}

      <p className="px-1 text-[12px] leading-relaxed text-ink-faint">
        Agent output is decision support for computational research. Verify
        evidence and validate candidates experimentally before acting on results.
      </p>
    </div>
  );
}
