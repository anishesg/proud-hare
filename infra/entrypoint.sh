#!/usr/bin/env bash
# Fargate / ECS entrypoint for a single bug-fix agent session.
#
# Environment contract (set by the task def or Step Functions):
#   REPO_SLUG           owner/name
#   ISSUE_NUMBER        int (or "")
#   CANDIDATE_S3        s3://bucket/key.json
#   RESULT_S3_PREFIX    s3://bucket/runs/<run-id>/
#   MAX_TURNS           hard turn cap (default 35) - enforced by claude --max-turns
#   MAX_WALL_SECONDS    hard wall-clock timeout (default 2700)
#   MAX_BUDGET_USD      dollar cap per session (default 1.50)
#   AWS_REGION          bedrock region
#   ANTHROPIC_MODEL     model id

set -euo pipefail

: "${REPO_SLUG:?REPO_SLUG required}"
: "${RESULT_S3_PREFIX:?RESULT_S3_PREFIX required}"
: "${AWS_REGION:?AWS_REGION required}"

export CLAUDE_CODE_USE_BEDROCK=1
export ANTHROPIC_MODEL="${ANTHROPIC_MODEL:-us.anthropic.claude-sonnet-4-5-20250929-v1:0}"
export MAX_WALL_SECONDS="${MAX_WALL_SECONDS:-2700}"
export MAX_BUDGET_USD="${MAX_BUDGET_USD:-1.00}"

RUN_DIR=/work/run
mkdir -p "$RUN_DIR"
cd /work

upload_artifacts() {
    if ! command -v aws >/dev/null 2>&1; then
        echo "[entrypoint] aws CLI not found; skipping upload"
        return
    fi
    aws s3 cp --recursive --only-show-errors "$RUN_DIR" "$RESULT_S3_PREFIX" || true
}
trap upload_artifacts EXIT

echo "[entrypoint] run-id=$(basename "$RESULT_S3_PREFIX") repo=$REPO_SLUG budget=\$${MAX_BUDGET_USD} wall=${MAX_WALL_SECONDS}s"
# Partial clone: fetch commits/trees immediately, defer blob contents until
# a file is actually read. On large TS monorepos (openclaw ~15k files, vllm
# ~10k) this saves ~30-60s of "Updating files" before the agent even starts.
# Falls back to a normal shallow clone on servers that don't support
# partial-clone filters.
git clone --depth=500 --filter=blob:none \
    "https://github.com/${REPO_SLUG}.git" /work/repo 2>&1 | tail -5 \
    || git clone --depth=500 "https://github.com/${REPO_SLUG}.git" /work/repo 2>&1 | tail -5

timeout --signal=TERM --kill-after=60 "$MAX_WALL_SECONDS" \
    python -m bot.agent_session \
        --repo-path /work/repo \
        --repo-slug "$REPO_SLUG" \
        --candidate-s3 "${CANDIDATE_S3:-}" \
        --issue-number "${ISSUE_NUMBER:-}" \
        --run-dir "$RUN_DIR" \
        --max-budget-usd "$MAX_BUDGET_USD"

echo "[entrypoint] session exited ok"
