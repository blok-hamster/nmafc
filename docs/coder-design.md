# nmafc-coder: memory whose ground truth is the repository

Status: design for a planned second code-memory layer; NOT built. The modules
listed under "What is built (milestone 1)" exist only in the private
nmafc-coder workspace that predates this repo — none of `src/nmafc/coder/` is
in this repository. What IS built here is the anchored-notes layer
(`src/nmafc/code/notes.py`), which implements mechanism 1 and part of 4 for
file- and symbol-anchored prose. This document is kept as the design record;
treat everything under the milestone heading as planned, not present.

## The thesis

A repository already records nearly everything an agent could remember about
it: the code, the comments, the git history, the tests. Storing compressed
prose observations about the code — the design of claude-mem and of every
trajectory-memory paper in the 2025–26 literature — re-creates a lossy copy of
information sitting one Read away, then pays to retrieve it forever, and the
copy rots because nothing compares it against the source.

nmafc-coder stores only what the repository does not record: the **causal
layer**. Why a change was made, what was tried and failed, which bug cost an
afternoon and how it was beaten. Every record is anchored to bytes on disk.

## The five mechanisms

1. **Hash-anchored verifiable memory.** Every lesson anchors to
   `(path, qualname, content_hash)`. Staleness is a comparison, not an
   estimate: hash mismatch → STALE, symbol gone → GONE. The conversational
   supersession detector measured killing correct facts at 17.9%; here there
   is nothing to misfire.
2. **Repo events as the lifecycle.** A test run reinforces lessons whose
   witnessing test passed and decays (halves weight, invalidates below 0.25)
   the ones it contradicted. A commit triggers scoped verification. A revert
   deterministically invalidates lessons and re-opens bugs whose fix anchors
   it undid — override detection without an extractor, because git states the
   contradiction.
3. **Bug memory keyed by error signature.** Traceback → normalized
   (basenames, no line numbers, numbers/strings/addresses → placeholders) →
   sha256. Retrieval on error is a hash lookup: exact, free, no near-misses.
4. **Zero always-on injection.** `digest()` renders verified lessons as
   pointer-plus-one-sentence lines (~20 tokens) under a hard budget, and is
   called only when an event gives a reason. The incumbent's most-complained-
   about behavior is injecting at every session and turn; ours is absence.
5. **Stage alignment by construction.** Retrieval keys on what the agent is
   doing: error → signature lookup; file edit → anchor verification; task
   start → scoped digest. The agent's own events are the phases.

## What is built (milestone 1)

- `src/nmafc/coder/schemas.py` — Anchor, LessonRecord (three tiers mirroring
  the conversational ones), BugRecord, TestOutcome, VerifyReport.
- `src/nmafc/coder/traceback.py` — parsing, normalization, signature hashing.
- `src/nmafc/coder/store.py` — SQLite store; lessons + anchors + bugs + an
  event log in one file, one transaction per lifecycle event.
- `src/nmafc/coder/lifecycle.py` — `verify`, `apply_test_run`,
  `apply_commit`, `apply_revert`; promotion rules (scratch→context at k≥3;
  context→invariant at k≥6 *with* test evidence).
- `src/nmafc/coder/render.py` — `digest(store, paths, budget_tokens)`.
- `src/nmafc/coder/hook.py` — PostToolUse adapter: pytest summaries →
  outcomes, traceback markers → bug sightings; fails silent, never blocks.
- `src/nmafc/coder/lesson_writer.py` — the only inference in the system.
  Commit diffs → 0–3 one-sentence lessons via Azure OpenAI (nmafc's existing
  `azure/<deployment>` provider; `.env` keys only: `AZURE_OPENAI_ENDPOINT`,
  `AZURE_OPENAI_API_KEY`, deployment from `NMAFC_CODER_AZURE_DEPLOYMENT` or
  `AZURE_OPENAI_DEPLOYMENT`). Gated twice: diffs below 5 lines cost nothing,
  and nothing runs at all unless `NMAFC_CODER_DISTILL=1`. Model-proposed
  anchors are validated against the symbol index and carry its content hash
  at birth; paragraphs are dropped rather than trimmed; duplicates are
  skipped; the report returns real token counts off the provider's usage
  accounting.
- 49 unit tests, all passing.

## Configuration (.env only, per the standing rule)

| Variable | Meaning | Default |
|---|---|---|
| `AZURE_OPENAI_ENDPOINT` | Azure resource endpoint | required for distill |
| `AZURE_OPENAI_API_KEY` | Azure key | required for distill |
| `NMAFC_CODER_AZURE_DEPLOYMENT` | deployment for lesson writing | falls back to `AZURE_OPENAI_DEPLOYMENT` |
| `NMAFC_CODER_DISTILL` | `1` enables inference on commits | off — zero tokens unless asked |
| `NMAFC_CODER_DIGEST` | `1` enables the session-start block | off — zero injection unless asked |

Everything else — the index, the bug store, the lifecycle, verification —
uses no model, no network, and no keys.

## What is not yet claimed

No benchmark numbers exist for the coding side. The conversational LoCoMo
result (71.4% vs 64.6% at −34% context) is evidence for the *shape* of the
trade, not for this domain. The coding claim awaits an AMB coding domain:
sequential SWE-bench slice, arms = nmafc-coder vs no-memory vs naive prose
memory vs claude-mem itself, scored on accuracy and token cost.
