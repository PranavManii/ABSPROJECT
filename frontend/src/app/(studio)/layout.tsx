import React from "react";
import { StudioShell } from "@/components/studio/studio-shell";
import { Providers } from "@/components/providers";

export default function StudioLayout({ children }: { children: React.ReactNode }) {
  return <Providers><StudioShell>{children}</StudioShell></Providers>;
}
