import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: {
    default: "PharmaIntelligence — BioFusion-MoE Architecture Atlas",
    template: "%s · PharmaIntelligence",
  },
  description:
    "Predict human intestinal absorption, oral bioavailability, and pharmacokinetic properties with an explainable multimodal AI research platform.",
  applicationName: "PharmaIntelligence",
  keywords: [
    "molecular intelligence",
    "ADME",
    "human intestinal absorption",
    "oral bioavailability",
    "computational chemistry",
    "BioFusion-MoE",
  ],
};

export const viewport: Viewport = {
  themeColor: "#070810",
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark h-full antialiased">
      <body className="min-h-full bg-background text-foreground">
        <a
          href="#main"
          className="sr-only focus:not-sr-only focus:fixed focus:top-4 focus:left-4 focus:z-[100] focus:rounded-lg focus:bg-popover focus:px-4 focus:py-2 focus:text-sm focus:shadow-lg"
        >
          Skip to content
        </a>
        {children}
      </body>
    </html>
  );
}
