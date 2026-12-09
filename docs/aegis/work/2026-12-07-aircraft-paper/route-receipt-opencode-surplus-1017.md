# Reviewer route receipt — OpenCode Surplus DeepSeek V4.1 Flash 1017

Verified 2026-12-08 (Asia/Calcutta), round 9 of the release goal.

## Requested and resolved route

- Requested by Darsh: `surplus/deepseek-v4.1-flash-1017` (corrected from 1016).
- Transport: OpenCode CLI, `opencode run --model surplus/deepseek-v4.1-flash-1017`.
- Binary: `C:\Users\Darsh Gupta\AppData\Roaming\npm\opencode.ps1`, version v2.0.32.
- Provider config: `C:\Users\Darsh Gupta\.config\opencode\opencode.jsonc` line 3 `"model": "surplus/deepseek-v4.1-flash-1017"`; provider block `surplus` with npm `@ai-sdk/openai-compatible`, baseURL `https://api.surplusintelligence.ai/v1`, apiKey from `{file:...surplus-api.key}`. Key contents were never read, printed or copied.

## Lightweight worker receipt (actual, not declared)

Prompt: `Reply with exactly: ROUTE_OK and nothing else.`

Observed stdout:

```
ROUTE_OK

> dsh ┬╖ deepseek-v4.1-flash-1017
```

The trailing footer line is OpenCode's own model-attribution banner, so the resolved model is `deepseek-v4.1-flash-1017` under the `dsh` agent. No fallback model was used; no alternative provider was configured or selected for this call.

## Contrast with the blocked path

DSH native subagent tooling refused the same route twice:

- `LLM provider "surplus" is not allowed for this Session`
- `child LLM route "surplus/deepseek-v4.1-flash-1017" is not allowed for this Session; without a recorded model-selection policy, explicit selection is limited to the parent route`

The order therefore correctly routed independent review through OpenCode rather than DSH's subagent mechanism. The DSH denial is a policy boundary, not a provider outage; it is recorded here so no later claim implies DSH dispatched these lanes.

## Scope of this receipt

It proves that the OpenCode Surplus 1017 route answers. It does not prove that any reviewer lane produced a competent, independent review, and it does not convert an internal AI review into acceptance by a venue. Each lane still needs its own recorded result, packet hash and verdict.

## Dispatch rules that follow from it

- Packets contain only sanitized research evidence: relative paths, frozen hashes, quoted numbers and short source excerpts. No byline or contact details, no credentials, no private transcripts, no host-local user paths.
- One lane per invocation, read-only, no file writes by the worker, no repository push or dataset upload.
- The lead integrates findings only after reading each returned artifact.
- A lane that returns blocked, off-topic or unverifiable output is recorded as failed rather than counted as a completed review.