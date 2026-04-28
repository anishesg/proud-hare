export function Metric({
  label,
  value,
  sub,
  trend,
}: {
  label: string;
  value: string;
  sub?: string;
  trend?: "up" | "down" | "flat";
}) {
  const dot =
    trend === "up" ? "bg-emerald-500" : trend === "down" ? "bg-red-500" : trend === "flat" ? "bg-ink-400" : "";
  return (
    <div className="flex flex-col gap-1 border border-ink-200 dark:border-ink-800 rounded-lg p-5">
      <div className="flex items-center gap-2">
        {dot && <span className={`inline-block size-1.5 rounded-full ${dot}`} />}
        <span className="text-xs uppercase tracking-wider text-ink-500">{label}</span>
      </div>
      <div className="text-3xl font-medium tabular tracking-tightest">{value}</div>
      {sub && <div className="text-xs text-ink-500 tabular">{sub}</div>}
    </div>
  );
}
