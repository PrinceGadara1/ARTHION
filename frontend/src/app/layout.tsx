import type { Metadata, Viewport } from "next";
import { Inter } from "next/font/google";
import { ThemeProvider } from "next-themes";

import { Providers } from "@/components/providers";
import { Sidebar } from "@/components/shell/Sidebar";
import { Topbar } from "@/components/shell/Topbar";

import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const siteUrl = process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000";

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f8fafc" },
    { media: "(prefers-color-scheme: dark)", color: "#0b1120" },
  ],
};

export const metadata: Metadata = {
  metadataBase: new URL(siteUrl),
  title: {
    default: "StockX — NSE/BSE AI Stock Analysis",
    template: "%s | StockX",
  },
  description:
    "NSE/BSE NIFTY 50 market overview, pre-computed trading signals, risk ratings, and AI-assisted stock analysis.",
  openGraph: {
    type: "website",
    locale: "en_IN",
    siteName: "StockX",
    title: "StockX — NSE/BSE AI Stock Analysis",
    description:
      "NSE/BSE NIFTY 50 market overview, pre-computed trading signals, risk ratings, and AI-assisted stock analysis.",
    url: "/",
  },
  twitter: {
    card: "summary",
    title: "StockX — NSE/BSE AI Stock Analysis",
    description:
      "NSE/BSE NIFTY 50 market overview, pre-computed trading signals, risk ratings, and AI-assisted stock analysis.",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={inter.variable} suppressHydrationWarning>
      <body className="min-h-screen bg-background font-sans text-foreground antialiased">
        <ThemeProvider attribute="class" defaultTheme="system" enableSystem>
          <Providers>
            <a
              href="#content"
              className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-md focus:bg-accent focus:px-3 focus:py-2 focus:text-sm focus:font-medium focus:text-white focus:outline-none"
            >
              Skip to content
            </a>
            <div className="flex min-h-screen flex-col">
              <Topbar />
              <div className="flex flex-1">
                <Sidebar />
                <main
                  id="content"
                  className="min-w-0 flex-1 px-4 py-6 pb-24 sm:px-6 md:px-8 md:py-8"
                >
                  {children}
                </main>
              </div>
            </div>
          </Providers>
        </ThemeProvider>
      </body>
    </html>
  );
}
