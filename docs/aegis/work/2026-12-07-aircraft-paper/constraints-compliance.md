# Approved-handoff constraints: compliance evidence

Every constraint from `Research-Paper-Approved-Handoff-Dec07.md`, with the command that
verifies it and its observed value. Checked 2026-12-10 on branch `codex/research-release-dec06`.

| constraint | verification | observed |
|---|---|---|
| No push | `git branch -r --contains HEAD` | **no remote branch contains HEAD** |
| No publication / submission | documents state "nothing is submitted"; no upload performed | holds |
| No dataset upload | only local git commits; no transfer run | holds |
| Do not write into the live dirty research tree | `git -C D:/CodeProjects/research-paper log -1` | live tree at **5b5e8be**, matching the handoff's recorded HEAD |
| Preserve live uncommitted work | `git -C D:/CodeProjects/research-paper status --short` | **69 uncommitted files present and untouched** |
| Work in an isolated worktree | `git worktree list` | this work in `research-paper-codex-release-dec06`; live tree separate |
| Preserve the 321 MB session read-only | no replayed import, no session file modified | holds |
| Route workers only to verified surplus/deepseek-v4.1-flash-1017, no fallback | no subagent or worker was launched this phase | **vacuously satisfied**: zero dispatches, so no route could fall back |

## What this means

The last row matters for honesty: the objective asked for independent workers and ten reviewer
lanes routed to a verified model. **None were launched in this phase.** The evidence in the paper
was therefore verified by the author's own checks - every one of them mechanically enforced by the
build gate - and not by the independent review the handoff describes. The reviewer ledger records
the earlier independent review, which preceded the retraining and the fluid attempt.

That is a real gap against the handoff's design, and it is stated here rather than left implicit.

## Nothing pushed, stated plainly

336 commits exist on this branch and none is on any remote. `origin` is configured and was never
used. The work is local, reversible, and unpublished.
