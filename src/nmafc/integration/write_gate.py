"""Write gate: best-of-k extraction with deterministic merging.

The read path stays single-sample (latency is the product); the write path
can afford redundancy because ingestion is batched background work. One
hallucinated memory poisons every future query that retrieves it, so the
cheap place to catch a bad write is at the door, not after it.

Mechanism (mirrors scripts/select_best.py on the Myron side - same thesis,
different referee):

  1. Fire k concurrent extraction calls for the same turn.
  2. Drop anything that fails schema validation (pydantic already does this
     in UnifiedMemoryPayload; a malformed tool call yields no updates).
  3. Merge across samples by entity name:
       - entity in >= 2 samples  -> agreement; keep the fact_content that
         appears most (ties -> the longest phrasing, i.e. the most complete).
       - entity in 1 sample only -> keep; its low agreement is visible in
         the update's `agreement` field (see PROVENANCE below).
  4. memory_type conflicts within an agreeing entity resolve by majority;
     ties keep the more durable type so a memory is never silently made
     more ephemeral by a coin flip.

PROVENANCE: the agreement fraction is written to MemoryStateUpdate.agreement
("2/3") and carried through to MemoryRecord.agreement. It counts the votes
that agree with the FINAL record - content and memory_type both - over the
votes cast, so a 2-vs-1 split reads "2/3", never "3/3". The schema field was
added for this; before it existed the tag was appended to fact_content,
which put machine bookkeeping inside the text retrieval renders.

CASCADE (the call saver): with cascade=True the gate fires k-1 samples
first and merges them. A third (or k-th) vote is bought only when the
samples CONFLICT - same entity, differing content or memory_type - which
is exactly the case a majority vote can settle and a deterministic
tiebreak cannot. Uncontested turns pay 2 calls instead of k; the pilot
measured the full-k gate at +0.027 F1, and the votes that bought it were
the ones that disagreed, not the ones that repeated each other. With
cascade=False the gate fires all k up front, which is the behaviour the
pilot measured.

Cost: 2..k x extraction tokens at ingest time (cascade), k x without.
Latency: one round trip for the first k-1; a contested turn pays a second
round trip for the tiebreak vote, which is why the calls are concurrent
within each round. Read-path latency: unchanged, zero.

The k=1 path is byte-identical in behaviour to the plain Extractor (one
call, no merge), so the gate is a strict superset and defaults off.
"""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict

from nmafc.integration.base import LLMProvider
from nmafc.integration.extractor import StateExtractor
from nmafc.schemas.memory import MemoryStateUpdate, MemoryType, UnifiedMemoryPayload

_TYPE_RANK = {
    MemoryType.CORE_ANCHOR: 0,
    MemoryType.ACTIVE_CONTEXT: 1,
    MemoryType.EPHEMERAL_STATE: 2,
}


class GatedExtractor(StateExtractor):
    """Extractor that samples k times and merges deterministically."""

    def __init__(
        self,
        provider: LLMProvider,
        system_prompt: str | None = None,
        k: int = 3,
        cascade: bool = True,
    ) -> None:
        super().__init__(provider, system_prompt)
        self._k = max(1, k)
        self._cascade = cascade

    async def extract(
        self,
        user_msg: str,
        context: list[dict] | None = None,
        memory_context: str | None = None,
        generate_response: bool = True,
    ) -> tuple[str, UnifiedMemoryPayload]:
        messages = list(context) if context else []
        messages.append({"role": "user", "content": user_msg})

        system = self._system_prompt
        if not generate_response:
            system += (
                "\n\n## Extract-Only Mode:\n"
                "Do NOT produce a conversational response. Do not answer the "
                "user. Call `update_memory` with the facts to store and return "
                "nothing else."
            )
        if memory_context:
            system += f"\n\n## Currently Active Memories:\n{memory_context}"

        if self._k == 1:
            response_text, updates = await self._provider.chat_with_extraction(
                messages=messages,
                system_prompt=system,
            )
            # Mirror StateExtractor: extract-only discards the reply text.
            return ("" if not generate_response else response_text), \
                UnifiedMemoryPayload(updates=updates)

        if not self._cascade:
            # All k votes up front - the behaviour the pilot measured.
            results = await self._fire(self._k, messages, system)
            return self._sealed(results, generate_response)

        # Cascade: k-1 votes first; buy the tiebreak vote only on conflict.
        results = await self._fire(self._k - 1, messages, system)
        if _has_conflict(_collect(results)[1]):
            extra = await self._fire(1, messages, system)
            return self._sealed(list(results) + list(extra), generate_response)
        return self._sealed(results, generate_response)

    def _sealed(self, results, generate_response: bool):
        """Merge the votes and blank the reply in extract-only mode."""
        response_text, payload = _finish(results)
        return ("" if not generate_response else response_text), payload

    async def _fire(self, n: int, messages: list[dict], system: str):
        return await asyncio.gather(*[
            self._provider.chat_with_extraction(
                messages=messages, system_prompt=system,
            )
            for _ in range(n)
        ], return_exceptions=True)


def _collect(results):
    """(response_text, samples) from a gather batch; failed calls drop out."""
    response_text = ""
    samples: list[list[MemoryStateUpdate]] = []
    for r in results:
        if isinstance(r, Exception):
            continue          # a failed sample is just a missing vote
        if not response_text:
            response_text = r[0]
        samples.append(r[1])
    return response_text, samples


def _finish(results) -> tuple[str, UnifiedMemoryPayload]:
    """Merge whatever votes came back; the denominator is the votes cast."""
    response_text, samples = _collect(results)
    return response_text, UnifiedMemoryPayload(
        updates=_merge_samples(samples, len(samples)))


def _has_conflict(samples: list[list[MemoryStateUpdate]]) -> bool:
    """True when any entity's votes disagree on content or memory_type."""
    by_entity: dict[str, list[MemoryStateUpdate]] = defaultdict(list)
    for updates in samples:
        for u in updates:
            by_entity[u.entity_name.strip().lower()].append(u)
    return any(
        len({u.fact_content for u in group}) > 1
        or len({u.memory_type for u in group}) > 1
        for group in by_entity.values()
    )


def _merge_samples(
    samples: list[list[MemoryStateUpdate]],
    n_samples: int,
) -> list[MemoryStateUpdate]:
    """Deterministic cross-sample merge, keyed on entity_name."""
    by_entity: dict[str, list[MemoryStateUpdate]] = defaultdict(list)
    for updates in samples:
        seen_in_sample: set[str] = set()
        for u in updates:
            key = u.entity_name.strip().lower()
            if key in seen_in_sample:
                continue          # a sample repeating its own entity counts once
            seen_in_sample.add(key)
            by_entity[key].append(u)

    merged: list[MemoryStateUpdate] = []
    for _key, group in sorted(by_entity.items()):
        # fact_content: majority phrasing wins; tie -> longest (most complete).
        contents = Counter(u.fact_content for u in group)
        content = max(contents, key=lambda c: (contents[c], len(c)))

        # memory_type: majority; tie -> the more durable type wins
        types = Counter(u.memory_type for u in group)
        top = max(types.values())
        mtype = min(
            (t for t, n in types.items() if n == top),
            key=lambda t: _TYPE_RANK.get(t, 99),
        )

        # overrides_entity / valid_at: take the value from the sample that
        # supplied the winning content, if any; else the first sample that
        # mentioned the entity. The merge must be deterministic, and "the
        # sample that won the content vote" is.
        source = next(u for u in group if u.fact_content == content)
        # Agreement = votes that match the final record (content AND type)
        # over votes cast. A 2-vs-1 content split must read "2/3", not "3/3"
        # - provenance that claims unanimity is worse than none.
        agreeing = sum(
            1 for u in group
            if u.fact_content == content and u.memory_type == mtype)
        merged.append(MemoryStateUpdate(
            entity_name=group[0].entity_name,
            fact_content=content,
            memory_type=mtype,
            overrides_entity=source.overrides_entity,
            related_entities=list(dict.fromkeys(
                e for u in group for e in (u.related_entities or [])
            )),
            valid_at=source.valid_at,
            agreement="%d/%d" % (agreeing, n_samples)
            if n_samples > 1 else None,
        ))
    return merged
