"""Unit tests for the write gate (GatedExtractor merge + cascade logic).

Cost contract under test:
  - cascade (default): k-1 votes first; a tiebreak vote is bought ONLY when
    samples conflict -> uncontested turns pay 2 calls, not k.
  - cascade=False fires all k up front (the behaviour the pilot measured).
  - k=1 is the plain extractor: one call, no merge, agreement stays None.
Provenance: the merge writes agreement ("2/3") to the update, never into
fact_content.
"""

import asyncio

from nmafc.integration.write_gate import GatedExtractor, _merge_samples
from nmafc.schemas.memory import MemoryStateUpdate, MemoryType


def upd(entity, fact, mtype=MemoryType.ACTIVE_CONTEXT, overrides=None,
        related=None, valid_at=None):
    return MemoryStateUpdate(
        entity_name=entity, fact_content=fact, memory_type=mtype,
        overrides_entity=overrides, related_entities=related or [],
        valid_at=valid_at,
    )


def test_majority_content_wins():
    samples = [
        [upd("job", "Maria is a doctor")],
        [upd("job", "Maria is a doctor")],
        [upd("job", "Maria is an astronaut")],
    ]
    merged = _merge_samples(samples, 3)
    assert len(merged) == 1
    assert merged[0].fact_content == "Maria is a doctor"
    assert merged[0].agreement == "2/3"


def test_tie_goes_to_longer_content():
    samples = [
        [upd("job", "Maria is a doctor")],
        [upd("job", "Maria is a doctor at St. Mary's hospital since May")],
    ]
    merged = _merge_samples(samples, 2)
    assert "St. Mary" in merged[0].fact_content


def test_type_tie_goes_durable():
    # 1 vote CoreAnchor vs 1 vote EphemeralState -> CoreAnchor wins
    samples = [
        [upd("pet", "Maria has a cat", MemoryType.CORE_ANCHOR)],
        [upd("pet", "Maria has a cat", MemoryType.EPHEMERAL_STATE)],
    ]
    merged = _merge_samples(samples, 2)
    assert merged[0].memory_type == MemoryType.CORE_ANCHOR


def test_type_majority_beats_durability():
    # 2 votes EphemeralState vs 1 CoreAnchor -> majority wins
    samples = [
        [upd("mood", "Maria is happy", MemoryType.EPHEMERAL_STATE)],
        [upd("mood", "Maria is happy", MemoryType.EPHEMERAL_STATE)],
        [upd("mood", "Maria is happy", MemoryType.CORE_ANCHOR)],
    ]
    merged = _merge_samples(samples, 3)
    assert merged[0].memory_type == MemoryType.EPHEMERAL_STATE


def test_duplicate_entity_in_one_sample_counts_once():
    samples = [
        [upd("job", "a"), upd("job", "b")],
        [upd("job", "a")],
        [upd("job", "a")],
    ]
    merged = _merge_samples(samples, 3)
    assert len(merged) == 1
    assert merged[0].agreement == "3/3"


def test_low_agreement_entity_is_tagged():
    samples = [
        [upd("solo", "only one sample saw this")],
        [upd("other", "something else")],
        [upd("third", "yet another")],
    ]
    merged = _merge_samples(samples, 3)
    solo = next(u for u in merged if u.entity_name == "solo")
    assert "[agree" not in solo.fact_content   # provenance is a field, not text
    assert solo.agreement == "1/3"


def test_related_entities_union_dedup():
    samples = [
        [upd("e", "x", related=["a", "b"])],
        [upd("e", "x", related=["b", "c"])],
        [upd("e", "x", related=["b", "c"])],
    ]
    merged = _merge_samples(samples, 3)
    assert sorted(merged[0].related_entities) == ["a", "b", "c"]


def test_failed_samples_just_dont_vote():
    samples = [
        [upd("job", "Maria is a doctor")],
        [],                       # schema-failed sample = no vote
        [upd("job", "Maria is a doctor")],
    ]
    merged = _merge_samples(samples, 3)
    assert merged[0].agreement == "2/3"


def test_single_sample_merges_clean_with_no_agreement():
    merged = _merge_samples([[upd("job", "a")]], 1)
    assert merged[0].agreement is None


class FakeProvider:
    """Counts calls; scripts its failures per call index."""

    def __init__(self, fail_at=()):
        self.calls = 0
        self._fail_at = set(fail_at)
        self.reply = [upd("job", "Maria is a doctor")]

    async def chat_with_extraction(self, messages, system_prompt):
        self.calls += 1
        if self.calls in self._fail_at:
            raise RuntimeError("route flake")
        return "resp", list(self.reply)


def test_gated_k1_matches_plain_extractor_path():
    p = FakeProvider()
    ex = GatedExtractor(p, k=1)
    text, payload = asyncio.run(ex.extract("hi"))
    assert p.calls == 1
    assert payload.updates[0].fact_content == "Maria is a doctor"
    assert payload.updates[0].agreement is None


def test_cascade_uncontested_pays_two_calls():
    # Two agreeing samples -> no conflict -> the tiebreak vote is never bought.
    p = FakeProvider()
    ex = GatedExtractor(p, k=3)          # cascade defaults on
    text, payload = asyncio.run(ex.extract("hi"))
    assert p.calls == 2
    assert payload.updates[0].agreement == "2/2"


def test_cascade_conflict_buys_the_tiebreak_vote():
    # The two upfront samples disagree on content -> third vote fires.
    p = FakeProvider()
    ex = GatedExtractor(p, k=3)
    original = p.chat_with_extraction
    seen = []

    async def scripted(messages, system_prompt):
        seen.append(1)
        if len(seen) == 2:
            return "resp", [upd("job", "Maria is an astronaut")]
        return await original(messages, system_prompt)

    p.chat_with_extraction = scripted
    text, payload = asyncio.run(ex.extract("hi"))
    assert len(seen) == 3
    assert payload.updates[0].fact_content == "Maria is a doctor"
    assert payload.updates[0].agreement == "2/3"


def test_cascade_type_conflict_also_buys_the_vote():
    # Content agrees but memory_type disagrees -> that is a conflict too.
    p = FakeProvider()
    ex = GatedExtractor(p, k=3)
    original = p.chat_with_extraction
    seen = []

    async def scripted(messages, system_prompt):
        seen.append(1)
        if len(seen) == 2:
            return "resp", [upd("job", "Maria is a doctor",
                                MemoryType.EPHEMERAL_STATE)]
        return await original(messages, system_prompt)

    p.chat_with_extraction = scripted
    text, payload = asyncio.run(ex.extract("hi"))
    assert len(seen) == 3
    assert payload.updates[0].memory_type == MemoryType.ACTIVE_CONTEXT
    assert payload.updates[0].agreement == "2/3"


def test_cascade_without_conflict_after_failure_stays_two_calls():
    # One of the two upfront votes fails -> single voter -> no conflict
    # detectable, so no tiebreak is bought. Votes cast = 1 -> agreement None.
    p = FakeProvider(fail_at={2})
    ex = GatedExtractor(p, k=3)
    text, payload = asyncio.run(ex.extract("hi"))
    assert p.calls == 2
    assert payload.updates[0].agreement is None


def test_no_cascade_fires_all_k_up_front():
    # The behaviour the pilot measured: k calls, every time.
    p = FakeProvider()
    ex = GatedExtractor(p, k=3, cascade=False)
    text, payload = asyncio.run(ex.extract("hi"))
    assert p.calls == 3
    assert payload.updates[0].agreement == "3/3"


def test_no_cascade_with_failure_still_merges_rest():
    p = FakeProvider(fail_at={2})
    ex = GatedExtractor(p, k=3, cascade=False)
    text, payload = asyncio.run(ex.extract("hi"))
    assert p.calls == 3
    assert payload.updates[0].fact_content == "Maria is a doctor"
    # A failed call is a vote not cast: 2 votes, both agreeing -> 2/2.
    assert payload.updates[0].agreement == "2/2"


def test_extract_only_mode_accepted_and_suppresses_reply():
    # Regression: remember() passes generate_response=False; before the fix
    # GatedExtractor.extract raised TypeError on the unexpected kwarg, which
    # made NMAFC_WRITE_GATE_K>1 unusable on the remember path.
    p = FakeProvider()
    ex = GatedExtractor(p, k=1)
    seen_prompts = []

    async def scripted(messages, system_prompt):
        seen_prompts.append(system_prompt)
        return "should be dropped", [upd("job", "Maria is a doctor")]

    p.chat_with_extraction = scripted
    text, payload = asyncio.run(ex.extract("hi", generate_response=False))
    assert text == ""                      # extract-only returns no reply text
    assert payload.updates[0].fact_content == "Maria is a doctor"
    assert any("Extract-Only Mode" in s for s in seen_prompts)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print("\n%d/%d passed" % (len(fns), len(fns)))
