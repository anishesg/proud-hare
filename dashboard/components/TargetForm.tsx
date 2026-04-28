"use client";

import { useState } from "react";

export function TargetForm() {
  const [url, setUrl] = useState("");
  const [max, setMax] = useState(3);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setMsg(null);
    try {
      const r = await fetch("/api/target", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ repo_url: url, max_candidates: max }),
      });
      const j = await r.json();
      if (!r.ok) {
        setMsg(`error: ${j.error ?? r.statusText}`);
      } else {
        setMsg(`queued · execution ${j.executionArn.split(":").pop()}`);
        setUrl("");
      }
    } catch (e) {
      setMsg(`network error`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="flex flex-col gap-3 border border-ink-200 dark:border-ink-800 rounded-lg p-5">
      <div className="flex items-center justify-between">
        <span className="text-xs uppercase tracking-wider text-ink-500">target run</span>
        <span className="text-[10px] text-ink-400">bypass cooldown · pick top 1–3 issues</span>
      </div>
      <div className="flex gap-2">
        <input
          type="url"
          required
          placeholder="https://github.com/openclaw/openclaw"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          className="flex-1 bg-transparent border border-ink-200 dark:border-ink-800 rounded-md px-3 py-2 text-sm font-mono focus:outline-none focus:border-ink-500"
        />
        <select
          value={max}
          onChange={(e) => setMax(Number(e.target.value))}
          className="bg-transparent border border-ink-200 dark:border-ink-800 rounded-md px-2 py-2 text-sm tabular"
        >
          <option value={1}>1</option>
          <option value={2}>2</option>
          <option value={3}>3</option>
        </select>
        <button
          type="submit"
          disabled={busy || !url}
          className="px-4 py-2 text-sm bg-ink-900 dark:bg-ink-100 text-ink-50 dark:text-ink-900 rounded-md disabled:opacity-50"
        >
          {busy ? "…" : "dispatch"}
        </button>
      </div>
      {msg && <div className="text-xs text-ink-500 font-mono">{msg}</div>}
    </form>
  );
}
