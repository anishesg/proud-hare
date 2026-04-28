import { Metric } from "@/components/Metric";
import { StatusDot } from "@/components/StatusDot";
import { TargetForm } from "@/components/TargetForm";
import { headers } from "next/headers";

export const dynamic = "force-dynamic";

type CostsResp = {
  models: {
    id: string;
    short: string;
    mtdIn: number;
    mtdOut: number;
    mtdCost: number;
    todayCost: number;
    priced: boolean;
  }[];
  totals: {
    mtdCost: number;
    todayCost: number;
    mtdInputTokens: number;
    mtdOutputTokens: number;
  };
  asOf: string;
};

type PRsResp = {
  prs: {
    number: number;
    title: string;
    state: "OPEN" | "MERGED" | "CLOSED";
    url: string;
    repository: { nameWithOwner: string };
    updatedAt: string;
    mergedAt: string | null;
    reviewDecision: string | null;
  }[];
  byState: { open: number; merged: number; closed: number };
  mergeRate30d: number | null;
  total: number;
};

type RunsResp = {
  runs: {
    name: string;
    status: string;
    startedAt: string;
    stoppedAt: string | null;
    durationSec: number | null;
  }[];
  summary: { running: number; succeededRate: number | null; lastRunAt: string | null } | null;
};

async function apiBase(): Promise<string> {
  const h = headers();
  const host = h.get("host") ?? "localhost:3030";
  const proto = h.get("x-forwarded-proto") ?? "http";
  return `${proto}://${host}`;
}

async function fetchJSON<T>(path: string): Promise<T | null> {
  try {
    const base = await apiBase();
    const r = await fetch(`${base}${path}`, { cache: "no-store" });
    if (!r.ok) return null;
    return (await r.json()) as T;
  } catch {
    return null;
  }
}

function usd(n: number | undefined | null): string {
  if (n === undefined || n === null || Number.isNaN(n)) return "—";
  if (n < 0.01) return "<$0.01";
  if (n < 10) return `$${n.toFixed(2)}`;
  if (n < 100) return `$${n.toFixed(1)}`;
  return `$${Math.round(n).toLocaleString()}`;
}

function relTime(iso: string | null): string {
  if (!iso) return "—";
  const diff = Date.now() - Date.parse(iso);
  if (diff < 60_000) return "just now";
  const m = Math.floor(diff / 60_000);
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ago`;
  const d = Math.floor(h / 24);
  return `${d}d ago`;
}

export default async function Page() {
  const [costs, prs, runs] = await Promise.all([
    fetchJSON<CostsResp>("/api/costs"),
    fetchJSON<PRsResp>("/api/prs"),
    fetchJSON<RunsResp>("/api/runs"),
  ]);

  const maxCost = costs?.models?.[0]?.mtdCost ?? 1;

  return (
    <main className="mx-auto max-w-6xl px-6 py-10 md:py-16">
      {/* Header */}
      <header className="flex items-baseline justify-between mb-10">
        <div>
          <h1 className="text-2xl font-medium tracking-tight">proud-hare</h1>
          <p className="text-xs text-ink-500 mt-1 tabular">
            autonomous OSS contribution agent · {new Date().toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric" })}
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs text-ink-500 tabular">
          <span className={`size-1.5 rounded-full ${runs?.summary?.running ? "bg-sky-500 animate-pulse" : "bg-emerald-500"}`} />
          {runs?.summary?.running ? `${runs.summary.running} running` : "idle"}
        </div>
      </header>

      {/* Metrics row */}
      <section className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-10">
        <Metric
          label="cost today"
          value={usd(costs?.totals.todayCost)}
          sub={costs ? "list-price equivalent" : ""}
        />
        <Metric
          label="cost mtd"
          value={usd(costs?.totals.mtdCost)}
          sub={
            costs
              ? `${(costs.totals.mtdInputTokens / 1_000_000).toFixed(1)}M in · ${(costs.totals.mtdOutputTokens / 1_000_000).toFixed(1)}M out`
              : ""
          }
        />
        <Metric
          label="open prs"
          value={`${prs?.byState.open ?? 0}`}
          sub={prs ? `${prs.total} total lifetime` : ""}
        />
        <Metric
          label="merge rate"
          value={prs?.mergeRate30d == null ? "—" : `${Math.round(prs.mergeRate30d * 100)}%`}
          sub="last 30d closed"
          trend={prs?.mergeRate30d == null ? undefined : prs.mergeRate30d > 0.5 ? "up" : prs.mergeRate30d > 0.2 ? "flat" : "down"}
        />
      </section>

      {/* Target form */}
      <section className="mb-10">
        <TargetForm />
      </section>

      {/* Two-column grid */}
      <section className="grid md:grid-cols-5 gap-6 mb-10">
        {/* Cost breakdown */}
        <div className="md:col-span-2 border border-ink-200 dark:border-ink-800 rounded-lg p-5">
          <div className="flex items-baseline justify-between mb-4">
            <h2 className="text-sm font-medium">cost by model · mtd</h2>
            <span className="text-[10px] text-ink-400">list price</span>
          </div>
          <ul className="space-y-3">
            {(costs?.models ?? []).slice(0, 8).map((m) => (
              <li key={m.id}>
                <div className="flex justify-between text-xs mb-1">
                  <span className="font-mono text-ink-700 dark:text-ink-300 truncate">{m.short}</span>
                  <span className="tabular text-ink-500">{usd(m.mtdCost)}</span>
                </div>
                <div className="h-0.5 bg-ink-100 dark:bg-ink-900 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-ink-900 dark:bg-ink-100"
                    style={{ width: `${Math.max(2, (m.mtdCost / maxCost) * 100)}%` }}
                  />
                </div>
              </li>
            ))}
            {!costs?.models?.length && (
              <li className="text-xs text-ink-500">no usage this month</li>
            )}
          </ul>
        </div>

        {/* Recent runs */}
        <div className="md:col-span-3 border border-ink-200 dark:border-ink-800 rounded-lg p-5">
          <div className="flex items-baseline justify-between mb-4">
            <h2 className="text-sm font-medium">recent runs</h2>
            <span className="text-[10px] text-ink-400 tabular">
              {runs?.summary?.succeededRate != null
                ? `${Math.round(runs.summary.succeededRate * 100)}% success · last 20`
                : ""}
            </span>
          </div>
          <ul className="divide-y divide-ink-100 dark:divide-ink-900">
            {(runs?.runs ?? []).slice(0, 10).map((r) => (
              <li key={r.name} className="py-2 flex items-center justify-between gap-4 text-xs">
                <div className="flex items-center gap-2 min-w-0">
                  <StatusDot state={r.status} />
                  <span className="font-mono text-ink-700 dark:text-ink-300 truncate">{r.name}</span>
                </div>
                <div className="flex items-center gap-4 text-ink-500 tabular shrink-0">
                  <span>{r.durationSec ? `${Math.floor(r.durationSec / 60)}m ${r.durationSec % 60}s` : "—"}</span>
                  <span className="w-16 text-right">{relTime(r.startedAt)}</span>
                </div>
              </li>
            ))}
            {!runs?.runs?.length && <li className="text-xs text-ink-500 py-3">no executions yet</li>}
          </ul>
        </div>
      </section>

      {/* PR table */}
      <section className="border border-ink-200 dark:border-ink-800 rounded-lg overflow-hidden">
        <div className="flex items-baseline justify-between px-5 py-4 border-b border-ink-200 dark:border-ink-800">
          <h2 className="text-sm font-medium">pull requests</h2>
          <div className="flex items-center gap-4 text-[10px] text-ink-500 tabular">
            <span><span className="inline-block size-1.5 rounded-full bg-sky-500 mr-1.5" />{prs?.byState.open ?? 0} open</span>
            <span><span className="inline-block size-1.5 rounded-full bg-emerald-500 mr-1.5" />{prs?.byState.merged ?? 0} merged</span>
            <span><span className="inline-block size-1.5 rounded-full bg-ink-400 mr-1.5" />{prs?.byState.closed ?? 0} closed</span>
          </div>
        </div>
        <ul className="divide-y divide-ink-100 dark:divide-ink-900">
          {(prs?.prs ?? []).slice(0, 30).map((p) => (
            <li key={p.url} className="px-5 py-3 flex items-center gap-4 text-xs hover:bg-ink-50 dark:hover:bg-ink-900/50 transition-colors">
              <StatusDot state={p.state} />
              <a
                href={p.url}
                target="_blank"
                rel="noreferrer"
                className="font-mono text-ink-500 hover:text-ink-900 dark:hover:text-ink-100 w-56 truncate shrink-0"
              >
                {p.repository.nameWithOwner}#{p.number}
              </a>
              <span className="flex-1 truncate text-ink-700 dark:text-ink-300">{p.title}</span>
              <span className="text-ink-500 tabular w-20 text-right shrink-0">{relTime(p.updatedAt)}</span>
            </li>
          ))}
          {!prs?.prs?.length && (
            <li className="px-5 py-6 text-xs text-ink-500">no PRs found — check `gh auth status`</li>
          )}
        </ul>
      </section>

      <footer className="mt-10 text-[10px] text-ink-400 tabular flex justify-between">
        <span>data refreshes on page load · costs are list-price estimates from cloudwatch token metrics</span>
        <span>{costs?.asOf ? `costs · ${new Date(costs.asOf).toLocaleTimeString()}` : ""}</span>
      </footer>
    </main>
  );
}
