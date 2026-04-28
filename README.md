# proud-hare

Automated bug-fixer for popular OSS repos. Runs on AWS (Fargate + Bedrock + Step Functions), finds real bugs via a cheap-to-expensive model funnel, and opens minimal, test-backed pull requests.

See `/Users/anishkataria/.claude/plans/i-want-to-build-proud-hare.md` for the full design.

## Local dev

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[dev]'
python -m bot.agent --repo langchain-ai/langchain --dry-run
```

## Layout

- `bot/` — pipeline modules (one per funnel layer)
- `bot/scanners/` — Layer 1 static analyzers
- `config/repos.yaml` — target repo list
- `prompts/` — versioned LLM prompts
- `infra/cdk/` — AWS deployment
- `tests/`
