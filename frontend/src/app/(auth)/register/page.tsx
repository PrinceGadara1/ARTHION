import { AuthForm } from "@/components/AuthForm";
import { safeNextPath } from "@/lib/safe-next";

interface RegisterPageProps {
  searchParams: Promise<{ next?: string | string[] }>;
}

export default async function RegisterPage({ searchParams }: RegisterPageProps) {
  const params = await searchParams;
  const rawNext = Array.isArray(params.next) ? params.next[0] : params.next;
  const nextPath = safeNextPath(rawNext);

  return <AuthForm mode="register" nextPath={nextPath} />;
}
