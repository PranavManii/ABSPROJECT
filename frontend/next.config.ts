import path from "node:path";
import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // This project is nested beneath the workspace's package lock. Set the
  // tracing boundary explicitly so production builds don't infer the parent
  // directory and emit a workspace-root warning.
  outputFileTracingRoot: path.join(__dirname, ".."),
  async redirects() {
    return [
      { source: "/design", destination: "/optimization", permanent: false },
      { source: "/lab", destination: "/advanced", permanent: false },
      { source: "/explainability", destination: "/advanced", permanent: false },
      { source: "/molecules", destination: "/analysis", permanent: false },
      { source: "/home", destination: "/", permanent: false },
    ];
  },
};

export default nextConfig;
