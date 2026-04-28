import { NextResponse } from "next/server";
import { gh } from "@/lib/aws";

export const revalidate = 120;

type GHPR = {
  number: number;
  title: string;
  state: "OPEN" | "CLOSED" | "MERGED";
  createdAt: string;
  updatedAt: string;
  url: string;
  repository: { nameWithOwner: string };
  isDraft: boolean;
  mergedAt: string | null;
  closedAt: string | null;
  reviewDecision: string | null;
};

export async function GET() {
  const fields =
    "number,title,state,createdAt,updatedAt,url,repository,isDraft,mergedAt,closedAt,reviewDecision";
  let prs: GHPR[] = [];
  try {
    prs = await gh<GHPR[]>(
      `search prs --author @me --limit 100 --json ${fields}`
    );
  } catch {
    prs = [];
  }

  const byState = {
    open: prs.filter((p) => p.state === "OPEN").length,
    merged: prs.filter((p) => p.state === "MERGED").length,
    closed: prs.filter((p) => p.state === "CLOSED" && !p.mergedAt).length,
  };

  const recentlyClosed = prs.filter(
    (p) => p.state !== "OPEN" && p.updatedAt > new Date(Date.now() - 30 * 86400_000).toISOString()
  );
  const mergeRate30d = recentlyClosed.length
    ? recentlyClosed.filter((p) => p.state === "MERGED").length / recentlyClosed.length
    : null;

  return NextResponse.json({
    prs: prs.slice(0, 50),
    byState,
    mergeRate30d,
    total: prs.length,
    asOf: new Date().toISOString(),
  });
}
