import { NextResponse } from "next/server";
import { aws } from "@/lib/aws";

type SMSummary = { stateMachineArn: string; name: string };

async function findWorkflowArn(): Promise<string | null> {
  const resp = await aws<{ stateMachines: SMSummary[] }>(
    `stepfunctions list-state-machines`
  );
  const sm = resp.stateMachines?.find((s) => /Workflow|ProudHare|proud-hare/i.test(s.name));
  return sm?.stateMachineArn ?? null;
}

export async function POST(req: Request) {
  const body = (await req.json().catch(() => ({}))) as {
    repo_url?: string;
    max_candidates?: number;
  };

  const url = body.repo_url?.trim();
  if (!url) {
    return NextResponse.json({ error: "repo_url required" }, { status: 400 });
  }
  const max = Math.max(1, Math.min(3, Number(body.max_candidates || 3)));

  const arn = await findWorkflowArn();
  if (!arn) {
    return NextResponse.json({ error: "workflow not found" }, { status: 500 });
  }

  const input = JSON.stringify({ target_repo_url: url, max_candidates: max });
  const escaped = input.replace(/'/g, `'\\''`);
  const resp = await aws<{ executionArn: string; startDate: string }>(
    `stepfunctions start-execution --state-machine-arn ${arn} --input '${escaped}'`
  );

  return NextResponse.json({
    executionArn: resp.executionArn,
    startedAt: resp.startDate,
    input: { repo_url: url, max_candidates: max },
  });
}
