"use client";

import React, { useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Toaster } from "sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { AuthProvider } from "@/lib/auth-context";

export function Providers({ children }: { children: React.ReactNode }) {
  const [queryClient] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            staleTime: 15_000,
            retry: 1,
            refetchOnWindowFocus: false,
          },
        },
      }),
  );

  return (
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <TooltipProvider delay={200}>{children}</TooltipProvider>
        <Toaster
          position="bottom-right"
          closeButton
          toastOptions={{
            style: {
              background: "var(--popover)",
              backdropFilter: "blur(20px)",
              border: "1px solid var(--border)",
              color: "var(--foreground)",
              borderRadius: "16px",
              boxShadow: "0 18px 46px -18px rgba(0,0,0,0.25)",
            },
          }}
        />
      </AuthProvider>
    </QueryClientProvider>
  );
}
