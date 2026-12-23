import type { Metadata, Viewport } from "next";
import { Instrument_Serif } from "next/font/google";
import localFont from "next/font/local";
import { ThemeProvider } from "next-themes";

import { AmbientBackgroundLoader } from "@/components/motion/AmbientBackgroundLoader";
import { Providers } from "@/components/providers";
import { Footer } from "@/components/shell/Footer";
import { Sidebar } from "@/components/shell/Sidebar";
import { Topbar } from "@/components/shell/Topbar";

import "./globals.css";

const geistSans = localFont({
  src: "./fonts/GeistVF.woff",
  variable: "--font-geist-sans",
  weight: "400 600",
  display: "swap",
  preload: false,
});

const geistMono = localFont({
  src: "./fonts/GeistMonoVF.woff",
  variable: "--font-geist-mono",
  weight: "400 600",
  display: "swap",
  preload: false,
});

const instrumentSerif = Instrument_Serif({
  subsets: ["latin"],
  weight: "400",
  style: ["normal", "italic"],
  variable: "--font-instrument-serif",
  display: "swap",
  preload: true,
});

const siteUrl = process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000";

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f6f3ec" },
    { media: "(prefers-color-scheme: dark)", color: "#07090f" },
  ],
};

export const metadata: Metadata = {
  metadataBase: new URL(siteUrl),
  title: {
    default: "ARTHION — Beyond Data. Into Intelligence.",
    template: "%s | ARTHION",
  },
  description:
    "AI-powered equity research, quantitative analytics and predictive market intelligence.",
  openGraph: {
    type: "website",
    locale: "en_IN",
    siteName: "ARTHION",
    title: "ARTHION — Beyond Data. Into Intelligence.",
    description:
      "AI-powered equity research, quantitative analytics and predictive market intelligence.",
    url: "/",
  },
  twitter: {
    card: "summary",
    title: "ARTHION — Beyond Data. Into Intelligence.",
    description:
      "AI-powered equity research, quantitative analytics and predictive market intelligence.",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} ${instrumentSerif.variable}`}
      suppressHydrationWarning
    >
      <body className="min-h-screen bg-background font-sans text-foreground antialiased selection:bg-accent/25 selection:text-foreground">
        <ThemeProvider attribute="class" defaultTheme="dark" enableSystem>
          <Providers>
            <AmbientBackgroundLoader />
            <a
              href="#content"
              className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-full focus:bg-accent focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-accent-foreground focus:shadow-lg focus:outline-none focus:ring-2 focus:ring-accent focus:ring-offset-2 focus:ring-offset-background"
            >
              Skip to content
            </a>
            <div className="relative flex min-h-screen flex-col">
              <Topbar />
              <Sidebar />
              <main
                id="content"
                className="min-w-0 flex-1 px-4 py-6 pb-12 sm:px-6 md:py-8 md:pl-24 md:pr-8 md:pb-14"
              >
                {children}
              </main>
              <Footer />
            </div>
          </Providers>
        </ThemeProvider>
      </body>
    </html>
  );
}
