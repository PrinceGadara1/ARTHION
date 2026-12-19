import { Briefcase } from "lucide-react";
import Link from "next/link";

import { requireUser } from "@/lib/session";

export const dynamic = "force-dynamic";

export default async function PortfolioPage() {
  const user = await requireUser("/portfolio");

  return (
    <main className="min-h-screen bg-slate-50 px-6 py-16 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      <div className="mx-auto max-w-2xl rounded-xl border border-slate-200 bg-white p-8 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-4 flex items-center gap-3">
          <Briefcase className="h-6 w-6 text-indigo-600 dark:text-indigo-400" />
          <h1 className="text-2xl font-semibold tracking-tight">Portfolio</h1>
        </div>
        <p className="text-sm text-slate-600 dark:text-slate-400">
          Signed in as <span className="font-medium text-slate-900 dark:text-slate-100">{user.email}</span>{" "}
          <span className="rounded-full bg-indigo-100 px-2 py-0.5 text-xs font-medium uppercase text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300">
            {user.tier}
          </span>
        </p>
        <p className="mt-4 text-xs text-slate-500 dark:text-slate-400">
          Protected placeholder page (guarded by both <code>src/proxy.ts</code> and <code>requireUser()</code>).
        </p>
        <div className="mt-6 flex gap-4 text-sm">
          <Link href="/settings" className="font-medium text-indigo-600 hover:underline dark:text-indigo-400">
            Settings
          </Link>
          <Link href="/" className="text-slate-600 hover:underline dark:text-slate-400">
            API Health
          </Link>
        </div>
      </div>
    </main>
  );
}
