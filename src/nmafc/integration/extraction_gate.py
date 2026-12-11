"""Extraction gate: decide which turns are worth an LLM extraction call.

remember() runs a full extraction on every stored turn, and the MCP channel
(memory_remember) fires it per conversation. Most turns carry nothing worth
storing -- greetings, acks, one-word reactions -- yet each pays the round
trip. LangMem's hot-path/background split, mem0's AsyncMemory and Letta all
make the same move: extract in the background, keep a per-turn call only for
critical facts.

Mechanism (classify_turn, pure and LLM-free):

  SKIP      anchored chatter -- greetings, thanks, acks, bare reactions.
            No call, no queue slot, no turn consumed.
  CRITICAL  turns that decay badly if they wait: explicit remember-me
            requests, health and medication, overrides of stored facts,
            file paths. Extracted immediately, per-turn, exactly as the
            ungated path does.
  PASS      everything else -- queued for ONE batched extraction at session
            end (NeuromorphicMemory.flush_pending_extraction), or
            auto-flushed when the queue reaches its cap.

GREEDY BY DESIGN. The gate may only SKIP when the text is confidently pure
chatter, and only fast-paths on a critical marker; unsure, it PASSES. A
missed fact is worse than an extra call -- a fact never extracted cannot be
retrieved by anything, at any tier, ever (the extraction prompt's own
words), while an extra call only costs what the ungated path was already
paying every turn. The SKIP vocabulary is therefore a small closed list, and
anything with a digit, a path-like token, or more than a short phrase of
text passes no matter how chatter-shaped it looks.

Trade-off, documented rather than hidden: facts from one flush stamp a
single turn (the flush turn), so within-batch ordering lives in the fact
text and the session date, not in turn numbers. Callers that need per-turn
stamps keep the gate off -- the default, byte-identical to the ungated
remember path. The queue cap (NMAFC_EXTRACTION_GATE_BATCH, default 8) also
bounds how much a caller that never flushes can lose: the cap forces a
flush, and close() warns rather than dropping silently.

Cost: a gated session pays one extraction call per critical turn plus one
per flush, against one per turn ungated. Latency: the critical path is
unchanged; queued turns pay nothing until flush. Read-path latency:
unchanged, zero.
"""

from __future__ import annotations

import re
from enum import Enum

__all__ = ["TurnQueue", "Verdict", "batch_text", "classify_turn"]


class Verdict(str, Enum):
    """What the heuristic gate says a turn needs. See module docstring."""

    SKIP = "skip"
    CRITICAL = "critical"
    PASS = "pass"


# Critical markers, checked before anything else. A false CRITICAL costs only
# the per-turn call the ungated path was already making, so these are allowed
# to be broad ("remember" also matches "remember when we..."). A false SKIP
# loses a fact forever, which is why SKIP is narrow and CRITICAL is not.
_CRITICAL_PATTERNS = (
    # Explicit remember-me requests
    re.compile(
        r"\b(remember|don'?t forget|do not forget|keep in mind|note that"
        r"|make a note|write (?:this|that) down|commit to memory|for the record)\b",
        re.I,
    ),
    # Health and safety: stale extraction here is the worst case
    re.compile(
        r"\b(allerg\w*|medic\w*|diagnos\w*|symptom\w*|prescri\w*|dosage|dose"
        r"|surgery|chronic|emergency)\b",
        re.I,
    ),
    # Overrides of something previously stored: the stale value should be
    # suppressed this turn, not whenever the session ends
    re.compile(
        r"\b(no longer|not anymore|changed my mind|i moved|i switched"
        r"|we switched|instead of|cancel\w*|discontinu\w*)\b",
        re.I,
    ),
    # Decisions and commitments
    re.compile(
        r"\b(decid\w*|final (?:answer|decision|plan)|going with"
        r"|we'?ll go with|conclusion is)\b",
        re.I,
    ),
    # A path-like token (src/nmafc/wrapper.py, C:\repo\file.py, ./a/b)
    re.compile(r"[\w.-]+[/\\][\w./\\-]+"),
    # A bare filename with a code extension
    re.compile(
        r"\b[\w-]+\.(?:py|js|ts|tsx|jsx|json|ya?ml|toml|md|txt|csv|sh|bat"
        r"|ps1|sql|html|css)\b"
    ),
)

# The closed SKIP vocabulary: single words and short phrases that are pure
# conversational grease. Anything not fully covered by this list passes.
_CHATTER_WORDS = frozenset(
    """
    hi hello hey hiya howdy sup yo thanks thank thx ty ok okay okey k kk
    cool nice great awesome lovely perfect lol lmao haha hahaha hehe wow omg
    bye goodbye later cya night morning afternoon evening tomorrow
    yes yeah yep yup no nope nah sure fine right true agreed ditto same
    got gotcha will done okie alright aight np welcome please sorry
    hmm hm oh ah um uh eh oof
    """.split()
)

_CHATTER_PHRASES = frozenset(
    phrase.strip().lower()
    for phrase in """
    thank you
    thanks a lot
    thanks so much
    many thanks
    no problem
    not a problem
    my pleasure
    you're welcome
    you are welcome
    good night
    good morning
    good afternoon
    good evening
    sounds good
    sounds great
    sounds fun
    that works
    works for me
    got it
    got it thanks
    okay thanks
    ok thanks
    yes please
    no thanks
    me too
    same here
    me as well
    as am i
    talk soon
    talk later
    see you
    see ya
    see you later
    catch you later
    i see
    i understand
    understood
    makes sense
    fair enough
    no worries
    all good
    it's fine
    its fine
    that's fine
    thats fine
    let me know
    sounds like a plan
    on it
    doing it now
    """.splitlines()
    if phrase.strip()
)

# Greedy backstops: past these, text is not confidently chatter even when
# every word is. A digit may be a date, dose, or version; a long message may
# bury a fact after a greeting.
_MAX_SKIP_CHARS = 120
_MAX_SKIP_WORDS = 3

_WORD_RE = re.compile(r"[a-z']+")


def classify_turn(text: str) -> Verdict:
    """Heuristic verdict for one user turn. Pure, no LLM, no I/O.

    Order matters: critical markers win over everything, then the narrow
    SKIP test, then PASS. See the module docstring for why the asymmetry
    (broad critical, narrow skip) is the greedy direction.
    """
    for pattern in _CRITICAL_PATTERNS:
        if pattern.search(text):
            return Verdict.CRITICAL

    stripped = text.strip()
    if len(stripped) > _MAX_SKIP_CHARS:
        return Verdict.PASS
    if any(ch.isdigit() for ch in stripped):
        return Verdict.PASS

    words = _WORD_RE.findall(stripped.lower())
    if not words:
        # Emoji, punctuation, whitespace: nothing extractable, but also
        # nothing critical (checked above), so skipping is safe.
        return Verdict.SKIP
    # Phrases before single words: "see you later" is chatter as a phrase
    # even though "you" alone is not on the word list, and the phrase list
    # is the more specific evidence.
    if stripped.lower().rstrip(".!?") in _CHATTER_PHRASES:
        return Verdict.SKIP
    if len(words) <= _MAX_SKIP_WORDS and all(w in _CHATTER_WORDS for w in words):
        return Verdict.SKIP
    return Verdict.PASS


class TurnQueue:
    """Ordered buffer of ungated turns awaiting one session-end extraction.

    `add` returns whether the caller should flush now (the cap was hit).
    `drain` empties the queue and returns its contents; `restore` puts a
    drained batch back after a failed extraction, which makes a flush
    at-least-once: a crash mid-ingest may re-extract the batch later, which
    duplicates facts, but never silently loses them. The write gate exists
    for callers who care about the difference.
    """

    def __init__(self, cap: int = 8) -> None:
        self.cap = max(1, cap)
        self._turns: list[tuple[str, str | None]] = []

    def add(self, user_msg: str, occurred_at: str | None) -> bool:
        self._turns.append((user_msg, occurred_at))
        return len(self._turns) >= self.cap

    def drain(self) -> list[tuple[str, str | None]]:
        turns = self._turns
        self._turns = []
        return turns

    def restore(self, turns: list[tuple[str, str | None]]) -> None:
        self._turns = list(turns) + self._turns

    def __len__(self) -> int:
        return len(self._turns)


def batch_text(turns: list[tuple[str, str | None]]) -> str:
    """Render a queued batch as the single user message the extractor sees.

    Blank-line join, no framing: the extraction prompt already handles a
    message touching several topics, and invented scaffolding ("these are
    queued turns...") would be text the extractor might mistake for content.
    """
    return "\n\n".join(text for text, _ in turns)
