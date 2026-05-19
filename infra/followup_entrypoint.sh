#!/usr/bin/env bash
# Fargate entrypoint for the PR follow-up agent.
#
# Environment contract (set by the task def or Step Functions):
#   REPO_SLUG           owner/name
#   PR_NUMBER           int
#   CONTEXT_S3          s3://bucket/followups/.../context.json
#   GITHUB_SECRET_ARN   secret with github_token, fork_owner, author_*
#   AWS_REGION          bedrock region

set -euo pipefail

: "${REPO_SLUG:?REPO_SLUG required}"
: "${PR_NUMBER:?PR_NUMBER required}"
: "${AWS_REGION:?AWS_REGION required}"

export CLAUDE_CODE_USE_BEDROCK=1
export ANTHROPIC_MODEL="${ANTHROPIC_MODEL:-us.anthropic.claude-sonnet-4-5-20250929-v1:0}"
export MAX_BUDGET_USD="${MAX_BUDGET_USD:-1.00}"

RUN_DIR=/work/run
mkdir -p "$RUN_DIR"
cd /work

upload_artifacts() {
    if [ -n "${RESULT_S3_PREFIX:-}" ] && command -v aws >/dev/null 2>&1; then
        aws s3 cp --recursive --only-show-errors "$RUN_DIR" "$RESULT_S3_PREFIX" || true
    fi
}
trap upload_artifacts EXIT

# Load secrets
SECRET_JSON=$(aws secretsmanager get-secret-value --secret-id "$GITHUB_SECRET_ARN" --query SecretString --output text)
GITHUB_TOKEN=$(echo "$SECRET_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin).get('github_token',''))")
FORK_OWNER=$(echo "$SECRET_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin).get('fork_owner',''))")
AUTHOR_NAME=$(echo "$SECRET_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin).get('author_name',''))")
AUTHOR_EMAIL=$(echo "$SECRET_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin).get('author_email',''))")

echo "[followup-entrypoint] repo=$REPO_SLUG pr=#$PR_NUMBER budget=\$${MAX_BUDGET_USD}"

# Resolve the PR branch name BEFORE cloning so we can fetch only what we need.
REPO_NAME="${REPO_SLUG#*/}"
eval "$(python3 -c "
import httpx
resp = httpx.get(
    'https://api.github.com/repos/${REPO_SLUG}/pulls/${PR_NUMBER}',
    headers={'Authorization': 'token ${GITHUB_TOKEN}', 'Accept': 'application/vnd.github+json'},
    timeout=15,
)
resp.raise_for_status()
pr = resp.json()
print(f'PR_BRANCH={pr[\"head\"][\"ref\"]}')
print(f'ACTUAL_FORK={pr[\"head\"][\"repo\"][\"full_name\"]}')
")"

if [ -z "$PR_BRANCH" ]; then
    echo "[followup-entrypoint] could not resolve PR branch - aborting" >&2
    exit 1
fi

# Use the actual fork from the PR head (may differ from FORK_OWNER if
# GitHub created the fork under a different account).
CLONE_REPO="${ACTUAL_FORK:-${FORK_OWNER}/${REPO_NAME}}"
echo "[followup-entrypoint] cloning fork ${CLONE_REPO} branch=${PR_BRANCH}"

git clone --depth=100 --branch "$PR_BRANCH" --single-branch \
    "https://x-access-token:${GITHUB_TOKEN}@github.com/${CLONE_REPO}.git" \
    /work/repo 2>&1 | tail -5

cd /work/repo
# Sanity check: HEAD must match the PR branch.
CURRENT_BRANCH=$(git rev-parse --abbrev-ref HEAD)
if [ "$CURRENT_BRANCH" != "$PR_BRANCH" ]; then
    echo "[followup-entrypoint] clone landed on '$CURRENT_BRANCH' not '$PR_BRANCH' - aborting" >&2
    exit 1
fi

git config user.name "$AUTHOR_NAME"
git config user.email "$AUTHOR_EMAIL"
cd /work

# Download context
if [ -n "${CONTEXT_S3:-}" ]; then
    aws s3 cp "$CONTEXT_S3" /tmp/context.json 2>/dev/null || true
fi

# Run the followup agent
python3 -c "
import json, sys
from pathlib import Path
from bot.followup import run_followup_agent

context = {}
ctx_file = Path('/tmp/context.json')
if ctx_file.exists():
    context = json.loads(ctx_file.read_text())

result = run_followup_agent(
    repo_path=Path('/work/repo'),
    run_dir=Path('$RUN_DIR'),
    repo_slug='$REPO_SLUG',
    pr_number=int('$PR_NUMBER'),
    review_comments=context.get('comments', ''),
    ci_logs=context.get('ci_logs', ''),
    github_token='$GITHUB_TOKEN',
    fork_owner='${ACTUAL_FORK%%/*}',
    author_name='$AUTHOR_NAME',
    author_email='$AUTHOR_EMAIL',
    max_budget_usd=float('$MAX_BUDGET_USD'),
)
print(json.dumps({'status': result.status, 'wall_seconds': result.wall_seconds}))
"

echo "[followup-entrypoint] done"
