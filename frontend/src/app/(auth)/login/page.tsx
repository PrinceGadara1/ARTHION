import type { Metadata } from "next";

import { AuthForm } from "@/components/AuthForm";
import { safeNextPath } from "@/lib/safe-next";

export const metadata: Metadata = {
  title: "Sign In",
  description: "Sign in to ARTHION for AI-powered equity research and market intelligence.",
};

interface LoginPageProps {
  searchParams: Promise<{ next?: string | string[] }>;
}

export default async function LoginPage({ searchParams }: LoginPageProps) {
  const params = await searchParams;
  const rawNext = Array.isArray(params.next) ? params.next[0] : params.next;
  const nextPath = safeNextPath(rawNext);

  return <AuthForm mode="login" nextPath={nextPath} />;
}
