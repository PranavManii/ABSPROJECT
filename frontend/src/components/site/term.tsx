"use client";

import React from "react";
import { Info } from "lucide-react";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

/**
 * Small accessible explanation tooltip for scientific terminology.
 */
export function Term({
  children,
  tip,
  className,
}: {
  children: React.ReactNode;
  tip: string;
  className?: string;
}) {
  return (
    <span className={cn("inline-flex items-center gap-1.5", className)}>
      <span>{children}</span>
      <Tooltip>
        <TooltipTrigger
          render={
            <button
              type="button"
              className="inline-flex size-4 shrink-0 items-center justify-center rounded-full text-ink-faint transition-colors hover:text-brand"
              aria-label={`Explain: ${typeof children === "string" ? children : tip}`}
            >
              <Info className="size-3.5" />
            </button>
          }
        />
        <TooltipContent className="max-w-[280px] text-xs leading-relaxed">
          {tip}
        </TooltipContent>
      </Tooltip>
    </span>
  );
}
