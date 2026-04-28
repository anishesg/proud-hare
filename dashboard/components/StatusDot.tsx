export function StatusDot({ state }: { state: string }) {
  const cls =
    state === "MERGED" || state === "SUCCEEDED"
      ? "bg-emerald-500"
      : state === "OPEN" || state === "RUNNING"
      ? "bg-sky-500"
      : state === "FAILED" || state === "TIMED_OUT" || state === "ABORTED"
      ? "bg-red-500"
      : "bg-ink-400";
  return <span className={`inline-block size-1.5 rounded-full ${cls}`} />;
}
