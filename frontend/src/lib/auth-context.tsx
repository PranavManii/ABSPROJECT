"use client";

import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  authApi,
  datasetsApi,
  projectsApi,
  trainingApi,
  API_V1,
  type ModelArtifactResponse,
  type ProjectResponse,
  type UserResponse,
} from "@/lib/api";

export type InterfaceMode = "beginner" | "advanced";

interface WorkspaceContextValue {
  user: UserResponse | null;
  isReady: boolean;
  connectionError: string | null;
  mode: InterfaceMode;
  setMode: (mode: InterfaceMode) => void;
  projects: ProjectResponse[];
  activeProjectId: string | null;
  setActiveProjectId: (id: string | null) => void;
  models: ModelArtifactResponse[];
  activeModelId: string | null;
  setActiveModelId: (id: string | null, manualOverride?: boolean) => void;
  isManualNonProductionModel: boolean;
  createProject: (name: string, description?: string) => Promise<ProjectResponse>;
  ensureModelReady: (onProgress?: (msg: string) => void) => Promise<{
    projectId: string;
    modelId: string;
  }>;
  retryConnection: () => void;
}

const WorkspaceContext = createContext<WorkspaceContextValue | null>(null);

type GuestCredentials = { email: string; password: string; fullName: string };

function randomToken(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  // crypto.randomUUID is restricted to secure contexts; LAN previews over
  // plain HTTP still need a unique guest identity.
  const bytes = new Uint8Array(16);
  if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
    crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < bytes.length; i += 1) bytes[i] = Math.floor(Math.random() * 256);
  }
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function newGuestCredentials(): GuestCredentials {
  return {
    email: `researcher-${randomToken().slice(0, 8)}@workspace.local`,
    password: randomToken(),
    fullName: "Research Workspace",
  };
}

function storeCredentials(creds: GuestCredentials) {
  localStorage.setItem("pi_guest_workspace_creds", JSON.stringify(creds));
}

function readCredentials(): GuestCredentials | null {
  const raw = localStorage.getItem("pi_guest_workspace_creds");
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as Partial<GuestCredentials>;
    if (
      typeof parsed.email !== "string" ||
      typeof parsed.password !== "string" ||
      typeof parsed.fullName !== "string"
    ) {
      return null;
    }
    return parsed as GuestCredentials;
  } catch {
    return null;
  }
}

function storeSession(tokens: {
  access_token: string;
  refresh_token: string;
}) {
  localStorage.setItem("pi_access_token", tokens.access_token);
  localStorage.setItem("pi_refresh_token", tokens.refresh_token);
}

async function bootstrapWorkspaceSession(): Promise<UserResponse> {
  const existingToken = localStorage.getItem("pi_access_token");
  if (existingToken) {
    try {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 5000);
      const res = await fetch(`${API_V1}/auth/me`, {
        headers: { Authorization: `Bearer ${existingToken}` },
        signal: ctrl.signal,
      });
      clearTimeout(t);
      if (res.ok) {
        return (await res.json()) as UserResponse;
      }
    } catch {
      /* fall through to provision */
    }
    localStorage.removeItem("pi_access_token");
    localStorage.removeItem("pi_refresh_token");
  }

  let creds = readCredentials();

  if (creds) {
    try {
      const loginRes = await authApi.login({
        email: creds.email,
        password: creds.password,
      });
      storeSession(loginRes);
      return loginRes.user;
    } catch {
      /* the local guest identity may be stale after a database reset */
    }
  }

  if (!creds) {
    creds = newGuestCredentials();
    storeCredentials(creds);
  }

  try {
    const regRes = await authApi.register({
      email: creds.email,
      full_name: creds.fullName,
      password: creds.password,
    });
    storeSession(regRes);
    return regRes.user;
  } catch (error) {
    const status = (error as { status?: number }).status;
    if (status !== 409 && status !== 400 && status !== 422) throw error;
  }

  // The saved email already exists but its password no longer matches. Replace
  // the unusable local identity instead of leaving the studio stuck offline.
  const replacement = newGuestCredentials();
  storeCredentials(replacement);
  const regRes = await authApi.register({
    email: replacement.email,
    full_name: replacement.fullName,
    password: replacement.password,
  });
  storeSession(regRes);
  return regRes.user;
}

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const queryClient = useQueryClient();
  const [user, setUser] = useState<UserResponse | null>(null);
  const [isReady, setIsReady] = useState(false);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [mode, setModeState] = useState<InterfaceMode>("beginner");
  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);
  const [manualModelOverride, setManualModelOverride] = useState(false);
  const [retryTick, setRetryTick] = useState(0);
  const modelInitLock = useRef<Promise<{ projectId: string; modelId: string }> | null>(
    null,
  );

  useEffect(() => {
    let active = true;
    const savedMode = localStorage.getItem("pi_interface_mode") as InterfaceMode | null;
    const savedProj = localStorage.getItem("pi_active_project_id");
    const savedModel = localStorage.getItem("pi_active_model_id");

    Promise.resolve().then(() => {
      if (!active) return;
      if (savedMode === "beginner" || savedMode === "advanced") setModeState(savedMode);
      if (savedProj) setSelectedProjectId(savedProj);
      if (savedModel) setSelectedModelId(savedModel);
    });

    bootstrapWorkspaceSession()
      .then((u) => {
        if (!active) return;
        setUser(u);
        setConnectionError(null);
      })
      .catch(() => {
        if (!active) return;
        setConnectionError(
          "Could not connect to the PharmaIntelligence backend service. Please ensure the API server is running on port 8000.",
        );
      })
      .finally(() => {
        if (active) setIsReady(true);
      });

    return () => {
      active = false;
    };
  }, [retryTick]);

  const setMode = useCallback((next: InterfaceMode) => {
    setModeState(next);
    localStorage.setItem("pi_interface_mode", next);
  }, []);

  const setActiveProjectId = useCallback((id: string | null) => {
    setSelectedProjectId(id);
    if (id) localStorage.setItem("pi_active_project_id", id);
    else localStorage.removeItem("pi_active_project_id");
  }, []);

  const setActiveModelId = useCallback((id: string | null, manualOverride = false) => {
    setSelectedModelId(id);
    setManualModelOverride(manualOverride);
    if (id && !manualOverride) localStorage.setItem("pi_active_model_id", id);
    else if (!id) localStorage.removeItem("pi_active_model_id");
  }, []);

  const { data: projects = [] } = useQuery({
    queryKey: ["projects", user?.id],
    queryFn: () => projectsApi.list(),
    enabled: !!user,
  });

  const activeProjectId = useMemo(() => {
    if (projects.length === 0) return null;
    if (selectedProjectId && projects.some((p) => p.id === selectedProjectId)) {
      return selectedProjectId;
    }
    return projects[0].id;
  }, [projects, selectedProjectId]);

  const { data: models = [] } = useQuery({
    queryKey: ["models", activeProjectId],
    queryFn: () => trainingApi.listModels(activeProjectId!),
    enabled: !!user && !!activeProjectId,
  });

  const activeModelId = useMemo(() => {
    if (models.length === 0) return null;
    if (manualModelOverride && selectedModelId && models.some((m) => m.id === selectedModelId)) {
      return selectedModelId;
    }
    const prod = models.find((m) => m.stage === "production");
    if (prod) {
      // A production checkpoint supersedes any stale locally cached experimental model.
      const selected = selectedModelId ? models.find((m) => m.id === selectedModelId) : undefined;
      if (selected && selected.stage === "production") {
        return selected.id;
      }
      return prod.id;
    }
    if (selectedModelId && models.some((m) => m.id === selectedModelId)) {
      return selectedModelId;
    }
    return models[0].id;
  }, [models, selectedModelId, manualModelOverride]);

  const isManualNonProductionModel = useMemo(() => {
    const active = models.find((m) => m.id === activeModelId);
    return Boolean(active && active.stage !== "production");
  }, [models, activeModelId]);

  const createProject = useCallback(
    async (name: string, description?: string) => {
      const proj = await projectsApi.create({ name, description });
      await queryClient.invalidateQueries({ queryKey: ["projects"] });
      setActiveProjectId(proj.id);
      return proj;
    },
    [queryClient, setActiveProjectId],
  );

  const ensureModelReady = useCallback(
    async (onProgress?: (msg: string) => void) => {
      let pid = activeProjectId;
      if (!pid) {
        onProgress?.("Initializing research workspace...");
        const u = user || (await bootstrapWorkspaceSession());
        setUser(u);
        const list = await projectsApi.list();
        pid = list[0]?.id ?? (await projectsApi.create({ name: "Default Research Workspace" })).id;
        setActiveProjectId(pid);
      }

      const existingModels = await trainingApi.listModels(pid);
      if (manualModelOverride && activeModelId && existingModels.some((m) => m.id === activeModelId)) {
        return { projectId: pid, modelId: activeModelId };
      }
      const production = existingModels.find((m) => m.stage === "production");
      if (production) {
        // A promoted production checkpoint supersedes any stale locally selected
        // model (for example one trained before a larger dataset was ingested).
        if (activeModelId !== production.id) setActiveModelId(production.id);
        return { projectId: pid, modelId: production.id };
      }
      if (activeModelId && existingModels.some((m) => m.id === activeModelId)) {
        return { projectId: pid, modelId: activeModelId };
      }
      if (existingModels.length > 0) {
        const chosen = existingModels[0];
        setActiveModelId(chosen.id);
        return { projectId: pid, modelId: chosen.id };
      }

      if (modelInitLock.current) {
        return modelInitLock.current;
      }

      modelInitLock.current = (async () => {
        try {
          onProgress?.("Preparing curated ADME reference dataset...");
          const datasets = await datasetsApi.list(pid!);
          const ds =
            datasets[0] ||
            (await datasetsApi.seed({
              project_id: pid!,
              source_type: "curated_adme",
              name: "Curated_ADME_Benchmark",
              version: "1.0.0",
            }));

          onProgress?.("Creating Bemis–Murcko scaffold split (zero leakage)...");
          const sp = await datasetsApi.split(ds.id, {
            split_method: "scaffold",
            val_ratio: 0.15,
            test_ratio: 0.15,
            seed: 42,
          });

          onProgress?.("Calibrating BioFusion-MoE multimodal AI model...");
          const trained = await trainingApi.trainBioFusion({
            project_id: pid!,
            dataset_id: ds.id,
            split_id: sp.id,
            model_name: "BioFusion-MoE",
            version: "1.0.0",
            epochs: 6,
            fusion_mode: "cross_attention",
            graph_arch: "graph_transformer",
          });

          await queryClient.invalidateQueries({ queryKey: ["models", pid] });
          await queryClient.invalidateQueries({ queryKey: ["datasets", pid] });
          if (!trained.model_id) {
            throw new Error("Model training did not return a model identifier.");
          }
          setActiveModelId(trained.model_id);
          return { projectId: pid!, modelId: trained.model_id };
        } finally {
          modelInitLock.current = null;
        }
      })();

      return modelInitLock.current;
    },
    [activeProjectId, activeModelId, manualModelOverride, user, queryClient, setActiveProjectId, setActiveModelId],
  );

  const retryConnection = useCallback(() => {
    setConnectionError(null);
    setRetryTick((n) => n + 1);
  }, []);

  const value = useMemo<WorkspaceContextValue>(
    () => ({
      user,
      isReady,
      connectionError,
      mode,
      setMode,
      projects,
      activeProjectId,
      setActiveProjectId,
      models,
      activeModelId,
      setActiveModelId,
      isManualNonProductionModel,
      createProject,
      ensureModelReady,
      retryConnection,
    }),
    [
      user,
      isReady,
      connectionError,
      mode,
      setMode,
      projects,
      activeProjectId,
      setActiveProjectId,
      models,
      activeModelId,
      setActiveModelId,
      isManualNonProductionModel,
      createProject,
      ensureModelReady,
      retryConnection,
    ],
  );

  return (
    <WorkspaceContext.Provider value={value}>{children}</WorkspaceContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(WorkspaceContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}

export const useWorkspace = useAuth;
