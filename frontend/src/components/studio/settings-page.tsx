"use client";

import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  Check,
  Copy,
  Database,
  KeyRound,
  Layers,
  Loader2,
  Plus,
  Server,
  Sparkles,
  Trash2,
} from "lucide-react";
import { authApi, systemApi } from "@/lib/api";
import { useWorkspace } from "@/lib/auth-context";
import {
  FieldLabel,
  InlineError,
  Panel,
  StatusPill,
  StudioPageHeader,
} from "@/components/studio/primitives";
import { cn } from "@/lib/utils";

export function SettingsPage() {
  const {
    user,
    projects,
    activeProjectId,
    setActiveProjectId,
    createProject,
    models,
    activeModelId,
    mode,
    setMode,
    connectionError,
    retryConnection,
  } = useWorkspace();
  const queryClient = useQueryClient();
  const [section,setSection]=useState("Workspace");

  const [projectName, setProjectName] = useState("");
  const [projectDescription, setProjectDescription] = useState("");
  const [creating, setCreating] = useState(false);
  const [keyName, setKeyName] = useState("Research API key");
  const [rawKey, setRawKey] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [confirmReset, setConfirmReset] = useState(false);

  const healthQuery = useQuery({
    queryKey: ["system-health"],
    queryFn: systemApi.health,
    refetchInterval: 30_000,
    retry: false,
  });
  const readyQuery = useQuery({
    queryKey: ["system-ready"],
    queryFn: systemApi.ready,
    refetchInterval: 30_000,
    retry: false,
  });

  const activeProject = projects.find((project) => project.id === activeProjectId);
  const activeModel = models.find((model) => model.id === activeModelId);

  const createKey = useMutation({
    mutationFn: () => authApi.createApiKey(keyName.trim() || "Research API key"),
    onSuccess: (data) => {
      setRawKey(data.raw_key);
      toast.success("API key created — copy it now");
    },
    onError: (error: Error) => toast.error(error.message),
  });

  const handleCreateProject = async () => {
    if (!projectName.trim()) {
      toast.error("Enter a project name");
      return;
    }
    setCreating(true);
    try {
      const project = await createProject(projectName.trim(), projectDescription.trim() || undefined);
      setProjectName("");
      setProjectDescription("");
      queryClient.invalidateQueries({ queryKey: ["projects"] });
      toast.success(`Project “${project.name}” created`);
    } catch (error) {
      toast.error((error as Error).message);
    } finally {
      setCreating(false);
    }
  };

  const copyKey = async () => {
    if (!rawKey) return;
    await navigator.clipboard.writeText(rawKey);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const resetWorkspace = () => {
    [
      "pi_access_token",
      "pi_refresh_token",
      "pi_guest_workspace_creds",
      "pi_active_project_id",
      "pi_active_model_id",
      "pi_interface_mode",
      "pi_sidebar_collapsed",
    ].forEach((key) => localStorage.removeItem(key));
    window.location.reload();
  };

  return (
    <div className="space-y-6">
      <StudioPageHeader
        eyebrow="Field station 09 / Workspace controls"
        title="Settings"
        description="Manage the active research project, interface detail level, API credentials, and backend connection."
      />

      <nav className="lab-tabs" aria-label="Settings sections">{["Workspace","Access & connection","Local session"].map(s=>
        <button key={s} className="rounded-lg px-3 py-2 text-sm" aria-current={section===s?"page":undefined} onClick={()=>setSection(s)}>{s}</button>)}</nav>
      <div className="grid gap-4 lg:grid-cols-2">
        {/* Workspace */}
        {section==="Workspace"&&<><Panel className="p-5">
          <h2 className="flex items-center gap-2 text-[13px] font-semibold text-ink">
            <Layers className="size-4 text-brand" />
            Research workspace
          </h2>
          <p className="mt-1 text-[12px] leading-relaxed text-ink-soft">
            Analyses, models, and predictions are isolated per project.
          </p>

          <div className="mt-4 space-y-1.5">
            <FieldLabel htmlFor="active-project">Active project</FieldLabel>
            <select
              id="active-project"
              value={activeProjectId ?? ""}
              onChange={(event) => setActiveProjectId(event.target.value || null)}
              className="h-10 w-full rounded-xl border border-border bg-card px-3 text-[12px] text-ink outline-none focus:border-brand/40"
            >
              {projects.length === 0 && <option value="">No projects yet</option>}
              {projects.map((project) => (
                <option key={project.id} value={project.id}>
                  {project.name}
                </option>
              ))}
            </select>
            {activeProject && (
              <p className="font-mono text-[12px] text-ink-faint">
                {activeProject.id} · isolation: {activeProject.isolation_mode}
              </p>
            )}
          </div>

          <div className="mt-5 space-y-2 border-t border-border pt-4">
            <p className="text-[12px] font-medium text-ink">Create a project</p>
            <input
              value={projectName}
              onChange={(event) => setProjectName(event.target.value)}
              placeholder="Project name"
              className="h-9 w-full rounded-lg border border-border bg-card px-2.5 text-[12px] text-ink outline-none placeholder:text-ink-faint focus:border-brand/40"
            />
            <input
              value={projectDescription}
              onChange={(event) => setProjectDescription(event.target.value)}
              placeholder="Description (optional)"
              className="h-9 w-full rounded-lg border border-border bg-card px-2.5 text-[12px] text-ink outline-none placeholder:text-ink-faint focus:border-brand/40"
            />
            <button
              type="button"
              onClick={handleCreateProject}
              disabled={creating}
              className="inline-flex h-9 items-center gap-1.5 rounded-full bg-primary px-3.5 text-[12px] font-medium text-white disabled:opacity-60"
            >
              {creating ? <Loader2 className="size-3 animate-spin" /> : <Plus className="size-3" />}
              Create project
            </button>
          </div>
        </Panel>

        {/* Interface */}
        <Panel className="p-5">
          <h2 className="flex items-center gap-2 text-[13px] font-semibold text-ink">
            <Sparkles className="size-4 text-brand" />
            Interface &amp; active model
          </h2>
          <p className="mt-1 text-[12px] leading-relaxed text-ink-soft">
            Beginner mode hides technical controls behind progressive disclosure.
            Advanced mode exposes inference parameters and scientific detail.
          </p>
          <div className="mt-4 grid grid-cols-2 gap-2">
            {[
              { value: "beginner" as const, title: "Beginner", description: "Essential inputs and plain-language results." },
              { value: "advanced" as const, title: "Advanced", description: "Modality toggles, PK sliders, raw detail." },
            ].map((option) => (
              <button
                key={option.value}
                type="button"
                onClick={() => setMode(option.value)}
                aria-pressed={mode === option.value}
                className={cn(
                  "rounded-xl border p-3 text-left transition-colors",
                  mode === option.value
                    ? "border-brand/30 bg-brand/[0.05]"
                    : "border-border bg-card hover:border-border",
                )}
              >
                <div className="flex items-center justify-between">
                  <span className="text-[12px] font-medium text-ink">{option.title}</span>
                  {mode === option.value && <Check className="size-3.5 text-brand" />}
                </div>
                <p className="mt-1 text-[12px] leading-relaxed text-ink-faint">{option.description}</p>
              </button>
            ))}
          </div>

          <div className="mt-5 space-y-2 border-t border-border pt-4">
            <p className="text-[12px] font-medium text-ink">Active model</p>
            {activeModel ? (
              <div className="rounded-xl border border-border bg-card p-3">
                <div className="flex items-center justify-between">
                  <p className="text-[12px] font-medium text-ink">{activeModel.name}</p>
                  <StatusPill tone={activeModel.stage === "production" ? "positive" : "brand"}>
                    {activeModel.stage}
                  </StatusPill>
                </div>
                <p className="mt-1 font-mono text-[12px] text-ink-faint">
                  v{activeModel.version} · {activeModel.architecture_type}
                </p>
              </div>
            ) : (
              <p className="text-[12px] text-ink-faint">
                No model yet. Run an analysis to provision the reference model.
              </p>
            )}
          </div>
        </Panel>

        {/* API key */}
        </>}{section==="Access & connection"&&<><Panel className="p-5">
          <h2 className="flex items-center gap-2 text-[13px] font-semibold text-ink">
            <KeyRound className="size-4 text-brand" />
            API access
          </h2>
          <p className="mt-1 text-[12px] leading-relaxed text-ink-soft">
            Create a scoped API key for programmatic access to the research API.
            Keys are shown once.
          </p>
          <div className="mt-4 flex flex-col gap-2 sm:flex-row">
            <input
              value={keyName}
              onChange={(event) => setKeyName(event.target.value)}
              placeholder="Key name"
              className="h-9 flex-1 rounded-lg border border-border bg-card px-2.5 text-[12px] text-ink outline-none placeholder:text-ink-faint focus:border-brand/40"
            />
            <button
              type="button"
              onClick={() => createKey.mutate()}
              disabled={createKey.isPending}
              className="h-9 shrink-0 rounded-full bg-primary px-3.5 text-[12px] font-medium text-white disabled:opacity-60"
            >
              {createKey.isPending ? <Loader2 className="size-3 animate-spin" /> : "Generate key"}
            </button>
          </div>
          {rawKey && (
            <div className="mt-3 rounded-xl border border-emerald-600/15 bg-emerald-500/10 p-3">
              <p className="text-[12px] font-medium text-emerald-300">
                Copy this key now — it will not be shown again.
              </p>
              <div className="mt-1.5 flex items-center gap-2">
                <code className="min-w-0 flex-1 truncate rounded bg-surface px-2 py-1 font-mono text-[12px] text-ink">
                  {rawKey}
                </code>
                <button
                  type="button"
                  onClick={copyKey}
                  className="flex size-7 shrink-0 items-center justify-center rounded-lg border border-emerald-600/20 bg-surface text-emerald-300"
                  aria-label="Copy API key"
                >
                  {copied ? <Check className="size-3" /> : <Copy className="size-3" />}
                </button>
              </div>
            </div>
          )}
          <p className="mt-3 text-[12px] leading-relaxed text-ink-faint">
            Signed in as {user?.email ?? "workspace user"}
            {user?.role ? ` · role: ${user.role}` : ""}.
          </p>
        </Panel>

        {/* Connection */}
        <Panel className="p-5">
          <h2 className="flex items-center gap-2 text-[13px] font-semibold text-ink">
            <Server className="size-4 text-brand" />
            Backend connection
          </h2>
          <div className="mt-3 space-y-2">
            <div className="flex items-center justify-between rounded-lg border border-border px-3 py-2">
              <span className="text-[12px] text-ink-soft">API health</span>
              <StatusPill tone={healthQuery.data?.status === "healthy" ? "positive" : "warning"}>
                {healthQuery.data?.status ?? (healthQuery.isError ? "unreachable" : "checking")}
              </StatusPill>
            </div>
            <div className="flex items-center justify-between rounded-lg border border-border px-3 py-2">
              <span className="text-[12px] text-ink-soft">Database</span>
              <span className="font-mono text-[12px] text-ink">
                {readyQuery.data?.database_url_scheme ?? "—"}
              </span>
            </div>
            <div className="flex items-center justify-between rounded-lg border border-border px-3 py-2">
              <span className="text-[12px] text-ink-soft">Neo4j knowledge graph</span>
              <StatusPill tone={readyQuery.data?.neo4j_enabled ? "positive" : "neutral"}>
                {readyQuery.data
                  ? readyQuery.data.neo4j_enabled
                    ? "enabled"
                    : "embedded fallback"
                  : readyQuery.isError
                    ? "unreachable"
                    : "checking"}
              </StatusPill>
            </div>
            <div className="flex items-center justify-between rounded-lg border border-border px-3 py-2">
              <span className="text-[12px] text-ink-soft">Celery workers</span>
              <StatusPill tone={readyQuery.data?.celery_enabled ? "positive" : "neutral"}>
                {readyQuery.data
                  ? readyQuery.data.celery_enabled
                    ? "enabled"
                    : "not configured"
                  : readyQuery.isError
                    ? "unreachable"
                    : "checking"}
              </StatusPill>
            </div>
          </div>
          {connectionError && <div className="mt-3"><InlineError message={connectionError} onRetry={retryConnection} /></div>}
          <button
            type="button"
            onClick={() => {
              healthQuery.refetch();
              readyQuery.refetch();
              retryConnection();
            }}
            className="mt-3 inline-flex h-8 items-center gap-1.5 rounded-full border border-border bg-surface px-3 text-[12px] font-medium text-ink-soft transition-colors hover:text-ink"
          >
            <Database className="size-3" />
            Recheck connection
          </button>
        </Panel>
        </>}
      </div>

      {/* Danger zone */}
      {section==="Local session"&&<Panel className="border-red-600/10 p-5">
        <h2 className="flex items-center gap-2 text-[13px] font-semibold text-ink">
          <Trash2 className="size-4 text-red-300" />
          Local workspace data
        </h2>
        <p className="mt-1 max-w-2xl text-[12px] leading-relaxed text-ink-soft">
          Clear the local session token, guest workspace credentials, and UI
          preferences stored in this browser. Server-side research data is not
          deleted.
        </p>
        {confirmReset ? (
          <div className="mt-3 flex items-center gap-2">
            <button
              type="button"
              onClick={resetWorkspace}
              className="h-8 rounded-full bg-red-600 px-3.5 text-[12px] font-medium text-white"
            >
              Confirm reset
            </button>
            <button
              type="button"
              onClick={() => setConfirmReset(false)}
              className="h-8 rounded-full border border-border bg-surface px-3.5 text-[12px] font-medium text-ink-soft"
            >
              Cancel
            </button>
          </div>
        ) : (
          <button
            type="button"
            onClick={() => setConfirmReset(true)}
            className="mt-3 h-8 rounded-full border border-red-600/20 bg-red-500/10 px-3.5 text-[12px] font-medium text-red-300"
          >
            Reset local workspace
          </button>
        )}
      </Panel>}
    </div>
  );
}
