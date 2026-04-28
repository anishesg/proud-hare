// Bedrock on-demand list prices (USD per 1M tokens). Updated 2026-Q1.
// Source: AWS Bedrock pricing page.

export type Price = { input: number; output: number };

export const MODEL_PRICES: Record<string, Price> = {
  "us.anthropic.claude-opus-4-6-v1": { input: 15.0, output: 75.0 },
  "us.anthropic.claude-sonnet-4-6": { input: 3.0, output: 15.0 },
  "us.anthropic.claude-haiku-4-5-20251001-v1:0": { input: 0.8, output: 4.0 },
  "us.anthropic.claude-sonnet-4-5-20250929-v1:0": { input: 3.0, output: 15.0 },
  "us.anthropic.claude-opus-4-5-20251101-v1:0": { input: 15.0, output: 75.0 },
  "us.anthropic.claude-opus-4-1-20250805-v1:0": { input: 15.0, output: 75.0 },
  "us.anthropic.claude-sonnet-4-20250514-v1:0": { input: 3.0, output: 15.0 },
  "us.anthropic.claude-3-haiku-20240307-v1:0": { input: 0.25, output: 1.25 },
  "us.amazon.nova-micro-v1:0": { input: 0.035, output: 0.14 },
  "us.amazon.nova-lite-v1:0": { input: 0.06, output: 0.24 },
  "us.amazon.nova-pro-v1:0": { input: 0.8, output: 3.2 },
  "amazon.nova-micro-v1:0": { input: 0.035, output: 0.14 },
  "amazon.nova-lite-v1:0": { input: 0.06, output: 0.24 },
  "us.meta.llama4-scout-17b-instruct-v1:0": { input: 0.17, output: 0.66 },
  "amazon.titan-embed-text-v2:0": { input: 0.02, output: 0.0 },
};

export function shortName(modelId: string): string {
  return modelId
    .replace(/^us\./, "")
    .replace(/^global\./, "")
    .replace(/^anthropic\./, "")
    .replace(/^amazon\./, "")
    .replace(/-\d{8}-v\d+:\d+$/, "")
    .replace(/-v\d+$/, "")
    .replace("claude-", "");
}

export function costFor(modelId: string, inTokens: number, outTokens: number): number {
  const p = MODEL_PRICES[modelId];
  if (!p) return 0;
  return (inTokens / 1_000_000) * p.input + (outTokens / 1_000_000) * p.output;
}
