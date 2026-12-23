/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "standalone",
  poweredByHeader: false,
  experimental: {
    inlineCss: true,
  },
  async redirects() {
    return [
      {
        source: "/portfolio",
        destination: "/watchlist",
        permanent: true,
      },
      {
        source: "/portfolio/:path*",
        destination: "/watchlist",
        permanent: true,
      },
    ];
  },
  async headers() {
    return [
      {
        source: "/sw.js",
        headers: [
          {
            key: "Cache-Control",
            value: "no-cache, no-store, must-revalidate",
          },
          {
            key: "Content-Type",
            value: "application/javascript; charset=utf-8",
          },
        ],
      },
    ];
  },
};

export default nextConfig;
