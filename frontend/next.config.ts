import type { NextConfig } from "next";

// Next.js config: standalone output makes our multi-stage Docker image super lightweight
const nextConfig: NextConfig = {
  output: "standalone",
  images: {
    unoptimized: true,
  },
};

export default nextConfig;
