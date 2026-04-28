# PR body template (reference)

Default skeleton when the target repo has no strong style convention. The fixer is responsible for adapting to each repo's actual style, derived from the three most recent merged PRs provided in its context.

```
Closes #{{ISSUE_NUMBER}}

{{ROOT_CAUSE_PARAGRAPH}}

{{FIX_DESCRIPTION_PARAGRAPH}}

Before:
```{{LANG}}
{{REPRO_BEFORE}}
```

After:
```{{LANG}}
{{REPRO_AFTER}}
```

Tests: added `{{TEST_PATH}}` covering this regression. Full suite passes locally.
```

## Absolute bans (enforced by regex guard post-generation)

The following strings trigger a hard block. The PR is discarded rather than sent.

- `Claude`
- `Anthropic`
- `Assisted-by`
- `Co-Authored-By: Claude`
- `Co-Authored-By: Anthropic`
- `Generated with`
- `AI-generated`
- `LLM-authored`
- `OpenAI`, `ChatGPT`, `GPT-4`, `Copilot`
- "written by an AI"
- "bot" as a standalone word

Author attribution must appear to come exclusively from the contributor's GitHub identity.
