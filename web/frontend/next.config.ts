import type { NextConfig } from "next";
import path from "node:path";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // Pin the workspace root to this app. Without it, Next walks up to the
  // user's home directory and picks up an unrelated package-lock.json.
  outputFileTracingRoot: path.resolve(process.cwd()),
};

export default nextConfig;
