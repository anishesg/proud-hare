import { NextResponse } from "next/server";
import { aws, monthStart } from "@/lib/aws";
import { MODEL_PRICES, costFor, shortName } from "@/lib/prices";

type MetricDatapoint = { Timestamp: string; Sum: number };

type ListMetricsResp = {
  Metrics: {
    Dimensions: { Name: string; Value: string }[];
    MetricName: string;
  }[];
};

type StatsResp = { Datapoints: MetricDatapoint[] };

export const revalidate = 60;

async function listModelIds(): Promise<string[]> {
  const resp = await aws<ListMetricsResp>(
    `cloudwatch list-metrics --namespace AWS/Bedrock --metric-name InputTokenCount`
  );
  const ids = new Set<string>();
  for (const m of resp.Metrics ?? []) {
    const modelDim = m.Dimensions.find((d) => d.Name === "ModelId");
    if (modelDim && m.Dimensions.length <= 2) ids.add(modelDim.Value);
  }
  return [...ids];
}

async function tokensForModel(
  modelId: string,
  metric: "InputTokenCount" | "OutputTokenCount",
  startIso: string,
  endIso: string,
  period: number
): Promise<number> {
  const resp = await aws<StatsResp>(
    `cloudwatch get-metric-statistics ` +
      `--namespace AWS/Bedrock --metric-name ${metric} ` +
      `--start-time ${startIso} --end-time ${endIso} ` +
      `--period ${period} --statistics Sum ` +
      `--dimensions Name=ModelId,Value=${modelId}`
  );
  return (resp.Datapoints ?? []).reduce((a, b) => a + (b.Sum || 0), 0);
}

export async function GET() {
  const now = new Date();
  const mtdStart = monthStart();
  const todayStart = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate()));

  const ids = await listModelIds();
  const models: {
    id: string;
    short: string;
    mtdIn: number;
    mtdOut: number;
    mtdCost: number;
    todayIn: number;
    todayOut: number;
    todayCost: number;
    priced: boolean;
  }[] = [];

  for (const id of ids) {
    const [mIn, mOut, tIn, tOut] = await Promise.all([
      tokensForModel(id, "InputTokenCount", mtdStart.toISOString(), now.toISOString(), 2_592_000),
      tokensForModel(id, "OutputTokenCount", mtdStart.toISOString(), now.toISOString(), 2_592_000),
      tokensForModel(id, "InputTokenCount", todayStart.toISOString(), now.toISOString(), 86_400),
      tokensForModel(id, "OutputTokenCount", todayStart.toISOString(), now.toISOString(), 86_400),
    ]);

    if (mIn + mOut === 0) continue;

    models.push({
      id,
      short: shortName(id),
      mtdIn: mIn,
      mtdOut: mOut,
      mtdCost: costFor(id, mIn, mOut),
      todayIn: tIn,
      todayOut: tOut,
      todayCost: costFor(id, tIn, tOut),
      priced: id in MODEL_PRICES,
    });
  }

  models.sort((a, b) => b.mtdCost - a.mtdCost);

  const totals = {
    mtdCost: models.reduce((a, m) => a + m.mtdCost, 0),
    todayCost: models.reduce((a, m) => a + m.todayCost, 0),
    mtdInputTokens: models.reduce((a, m) => a + m.mtdIn, 0),
    mtdOutputTokens: models.reduce((a, m) => a + m.mtdOut, 0),
  };

  return NextResponse.json({ models, totals, asOf: now.toISOString() });
}
