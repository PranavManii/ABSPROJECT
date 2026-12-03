"use client";

import React from "react";
import { AlertTriangle, Loader2, RotateCcw } from "lucide-react";
import { cn } from "@/lib/utils";

export function StudioPageHeader({
  eyebrow,
  title,
  description,
  actions,
}: {
  eyebrow?: string;
  title: string;
  description?: string;
  actions?: React.ReactNode;
}) {
  return (
    <header className="studio-header">
      <div>
        {eyebrow && (
          <p className="folio">
            {eyebrow}
          </p>
        )}
        <h1>
          {title}
        </h1>
        {description && (
          <p className="mt-1.5 max-w-2xl text-[13.5px] leading-relaxed text-ink-soft">
            {description}
          </p>
        )}
      </div>
      {actions && <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div>}
    </header>
  );
}

export function Panel({
  children,
  className,
  flat = false,
}: {
  children: React.ReactNode;
  className?: string;
  flat?: boolean;
}) {
  return (
    <section
      className={cn(
        "rounded-2xl",
        flat ? "panel-flat" : "panel",
        className,
      )}
    >
      {children}
    </section>
  );
}

export function PanelHeader({
  title,
  description,
  icon,
  action,
}: {
  title: string;
  description?: string;
  icon?: React.ReactNode;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex items-start justify-between gap-3 border-b border-border px-5 py-4">
      <div className="flex items-start gap-3">
        {icon && (
          <span className="mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-lg bg-brand/[0.08] text-brand">
            {icon}
          </span>
        )}
        <div>
          <h2 className="text-[14px] font-semibold tracking-[-0.01em] text-ink">
            {title}
          </h2>
          {description && (
            <p className="mt-0.5 text-[12px] leading-relaxed text-ink-soft">
              {description}
            </p>
          )}
        </div>
      </div>
      {action}
    </div>
  );
}

export function StatusPill({
  tone = "neutral",
  children,
}: {
  tone?: "neutral" | "positive" | "warning" | "danger" | "brand";
  children: React.ReactNode;
}) {
  const tones = {
    neutral: "bg-muted text-ink-soft border-transparent",
    positive: "bg-emerald-500/10 text-emerald-300 border-emerald-600/15",
    warning: "bg-amber-500/10 text-amber-300 border-amber-600/15",
    danger: "bg-red-500/10 text-red-300 border-red-600/15",
    brand: "bg-brand/[0.08] text-brand border-brand/15",
  } as const;
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[12px] font-medium",
        tones[tone],
      )}
    >
      {children}
    </span>
  );
}

export function Bar({
  value,
  tone = "brand",
  className,
}: {
  value: number;
  tone?: "brand" | "science" | "emerald" | "amber";
  className?: string;
}) {
  const tones = {
    brand: "bg-gradient-to-r from-brand to-primary",
    science: "bg-gradient-to-r from-science to-brand",
    emerald: "bg-gradient-to-r from-emerald-400 to-emerald-600",
    amber: "bg-gradient-to-r from-amber-400 to-amber-600",
  } as const;
  const safeValue = typeof value === "number" && Number.isFinite(value) ? value : 0;
  return (
    <div className={cn("h-1.5 w-full overflow-hidden rounded-full bg-muted", className)}>
      <div
        className={cn("h-full rounded-full transition-[width] duration-700", tones[tone])}
        style={{ width: `${Math.max(0, Math.min(100, safeValue))}%` }}
      />
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
  className,
}: {
  icon?: React.ReactNode;
  title: string;
  description?: string;
  action?: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "flex flex-col items-center justify-center rounded-2xl border border-dashed border-border bg-surface px-6 py-14 text-center",
        className,
      )}
    >
      {icon && (
        <span className="mb-4 flex size-11 items-center justify-center rounded-2xl bg-brand/[0.07] text-brand">
          {icon}
        </span>
      )}
      <h3 className="text-[15px] font-semibold tracking-[-0.01em] text-ink">{title}</h3>
      {description && (
        <p className="mt-1.5 max-w-sm text-[12.5px] leading-relaxed text-ink-soft">
          {description}
        </p>
      )}
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

export function InlineError({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="flex flex-col gap-3 rounded-xl border border-red-400/30 bg-red-500/10 px-4 py-3 text-[12.5px] text-red-300 sm:flex-row sm:items-center sm:justify-between">
      <span className="flex items-start gap-2">
        <AlertTriangle className="mt-0.5 size-4 shrink-0" />
        {message}
      </span>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-red-400/30 bg-surface px-2.5 py-1.5 text-[12px] font-medium text-red-300 transition-colors hover:bg-surface"
        >
          <RotateCcw className="size-3" />
          Try again
        </button>
      )}
    </div>
  );
}

export function LoadingBlock({ label = "Loading" }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-2.5 rounded-2xl border border-border bg-surface px-6 py-14 text-[12.5px] text-ink-soft">
      <Loader2 className="size-4 animate-spin text-brand" />
      {label}…
    </div>
  );
}

export function Disclaimer({ children }: { children?: React.ReactNode }) {
  return (
    <p className="text-[12px] leading-relaxed text-ink-faint">
      {children ??
        "Computational research screening platform — not for clinical diagnosis or replacement of laboratory experiments."}
    </p>
  );
}

export function FieldLabel({
  htmlFor,
  children,
  hint,
}: {
  htmlFor?: string;
  children: React.ReactNode;
  hint?: React.ReactNode;
}) {
  return (
    <label
      htmlFor={htmlFor}
      className="flex items-center justify-between gap-2 text-[12px] font-medium text-ink-soft"
    >
      <span>{children}</span>
      {hint && <span className="font-normal text-ink-faint">{hint}</span>}
    </label>
  );
}
