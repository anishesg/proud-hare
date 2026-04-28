import { exec } from "node:child_process";
import { promisify } from "node:util";

const execAsync = promisify(exec);

export const REGION = process.env.AWS_REGION ?? "us-east-1";

export async function aws<T = unknown>(args: string): Promise<T> {
  const { stdout } = await execAsync(`aws ${args} --region ${REGION} --output json`, {
    maxBuffer: 16 * 1024 * 1024,
  });
  return JSON.parse(stdout || "null");
}

export async function gh<T = unknown>(args: string): Promise<T> {
  const { stdout } = await execAsync(`gh ${args}`, { maxBuffer: 16 * 1024 * 1024 });
  try {
    return JSON.parse(stdout) as T;
  } catch {
    return stdout as unknown as T;
  }
}

export function isoDay(d: Date): string {
  return d.toISOString().slice(0, 10);
}

export function monthStart(): Date {
  const d = new Date();
  return new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), 1));
}
