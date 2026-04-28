import { NextResponse } from "next/server";
import { aws } from "@/lib/aws";

export const revalidate = 30;

type SMSummary = { stateMachineArn: string; name: string };
type ExecSummary = {
  executionArn: string;
  name: string;
  status: "RUNNING" | "SUCCEEDED" | "FAILED" | "TIMED_OUT" | "ABORTED";
  startDate: string;
  stopDate?: string;
};

async function findWorkflowArn(): Promise<string | null> {
  const resp = await aws<{ stateMachines: SMSummary[] }>(
    `stepfunctions list-state-machines`
  );
  const sm = resp.stateMachines?.find((s) => /Workflow|ProudHare|proud-hare/i.test(s.name));
  return sm?.stateMachineArn ?? null;
}

export async function GET() {
  const arn = await findWorkflowArn();
  if (!arn) {
    return NextResponse.json({ runs: [], summary: null, asOf: new Date().toISOString() });
  }

  const resp = await aws<{ executions: ExecSummary[] }>(
    `stepfunctions list-executions --state-machine-arn ${arn} --max-items 30`
  );
  const runs = (resp.executions ?? []).map((e) => ({
    name: e.name,
    status: e.status,
    startedAt: e.startDate,
    stoppedAt: e.stopDate ?? null,
    durationSec: e.stopDate
      ? Math.round((Date.parse(e.stopDate) - Date.parse(e.startDate)) / 1000)
      : null,
    arn: e.executionArn,
  }));

  const last20 = runs.slice(0, 20);
  const summary = {
    running: runs.filter((r) => r.status === "RUNNING").length,
    succeededRate:
      last20.filter((r) => r.status !== "RUNNING").length > 0
        ? last20.filter((r) => r.status === "SUCCEEDED").length /
          last20.filter((r) => r.status !== "RUNNING").length
        : null,
    lastRunAt: runs[0]?.startedAt ?? null,
  };

  return NextResponse.json({ runs, summary, arn, asOf: new Date().toISOString() });
}
