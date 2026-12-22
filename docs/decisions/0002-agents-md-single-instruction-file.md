# 0002: AGENTS.md is the single instruction file
Date: 2026-12-13 · Status: accepted · Task: none

## Context
CLAUDE.md had grown to 256 lines (about 79 KB) and was loaded in full at the start of every Claude Code session. Roughly nine tenths of it described architecture and layout that an agent can read from the repository, or told the history of past incidents. Codex did not read it at all, and an untouched AGENTS.md template sat beside it.

## Decision
AGENTS.md is the only instruction file and is read by both Claude Code and Codex. It keeps the exact commands, the gotchas, and a short Claude Code section. CLAUDE.md contains only the line `@AGENTS.md`.

The detailed contracts, their reasons and their incident history were moved word for word into feature maps under `.claude/skills/verify-repo/references/features/`, one file per area, so no reasoning was deleted. The old text is also in git history (CLAUDE.md before this change).

## Alternatives considered
- Keep CLAUDE.md as it was and add a short AGENTS.md: two files drift apart and Codex would miss the gotchas.
- Delete the architecture text: loses the reasons behind fail-instead-of-drop, operating points, seeds and the coverage guard.

## Consequences
An agent that changes an area must open its feature map; AGENTS.md points to them. A new gotcha goes into AGENTS.md only if an agent cannot learn it by reading the repository; a new contract goes into the matching feature map.
