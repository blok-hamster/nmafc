"""Unit tests for the extraction gate (classify_turn + remember wiring).

Cost contract under test:
  - SKIP turns cost no LLM call and consume no turn.
  - CRITICAL turns extract per-turn, exactly like the ungated path.
  - PASS turns queue; ONE batched call at flush; the cap force-flushes;
    close() flushes best-effort.
  - Greedy: unsure text PASSES; a false SKIP must be impossible for text
    with digits, length, or any word outside the closed chatter list.
Gate off (default): remember() is byte-identical to the ungated path.
"""

from __future__ import annotations

import asyncio
import sys

import pytest

sys.path.insert(0, "src")

from nmafc.integration.base import EmbeddingProvider, LLMProvider
from nmafc.integration.extraction_gate import (
    TurnQueue,
    Verdict,
    batch_text,
    classify_turn,
)
from nmafc.schemas.memory import MemoryStateUpdate, MemoryType
from nmafc.storage.config import NMafcConfig
from nmafc.wrapper import NeuromorphicMemory

EMBED_DIM = 8


class MockEmbedder(EmbeddingProvider):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * EMBED_DIM
            for i, ch in enumerate(text.encode("utf-8")[:EMBED_DIM]):
                vec[i % EMBED_DIM] += (ch % 31) / 31.0
            out.append(vec)
        return out


class MockLLMProvider(LLMProvider):
    """Counts extraction calls; queues canned responses."""

    def __init__(self) -> None:
        self._queue: list[tuple[str, list[MemoryStateUpdate]]] = []
        self.call_count = 0
        self.seen_user_msgs: list[str] = []

    def add_response(self, text: str, updates: list[MemoryStateUpdate]) -> None:
        self._queue.append((text, updates))

    async def chat_with_extraction(
        self, messages: list[dict], system_prompt: str
    ) -> tuple[str, list[MemoryStateUpdate]]:
        self.call_count += 1
        self.seen_user_msgs.append(
            next((m["content"] for m in reversed(messages)
                  if m.get("role") == "user"), "")
        )
        if not self._queue:
            return "", []
        return self._queue.pop(0)


def _fact(text: str, entity: str = "pet") -> MemoryStateUpdate:
    return MemoryStateUpdate(
        entity_name=entity, fact_content=text, memory_type=MemoryType.CORE_ANCHOR,
    )


@pytest.fixture
def config(tmp_path) -> NMafcConfig:
    cfg = NMafcConfig()
    cfg.storage.hot_uri = str(tmp_path / "hot.lancedb")
    cfg.storage.cold_uri = str(tmp_path / "cold.db")
    cfg.storage.event_log_uri = str(tmp_path / "events.jsonl")
    cfg.storage.agent_id = "agent-a"
    cfg.storage.conversation_id = "conv-1"
    cfg.storage.embedding_dim = EMBED_DIM
    return cfg


def _memory(config, llm, gate: bool, batch: int = 8) -> NeuromorphicMemory:
    import os

    old_gate = os.environ.get("NMAFC_EXTRACTION_GATE")
    old_batch = os.environ.get("NMAFC_EXTRACTION_GATE_BATCH")
    os.environ["NMAFC_EXTRACTION_GATE"] = "1" if gate else ""
    os.environ["NMAFC_EXTRACTION_GATE_BATCH"] = str(batch)
    try:
        mem = NeuromorphicMemory(
            llm_provider=llm, embedding_provider=MockEmbedder(), config=config,
        )
    finally:
        if old_gate is None:
            os.environ.pop("NMAFC_EXTRACTION_GATE", None)
        else:
            os.environ["NMAFC_EXTRACTION_GATE"] = old_gate
        if old_batch is None:
            os.environ.pop("NMAFC_EXTRACTION_GATE_BATCH", None)
        else:
            os.environ["NMAFC_EXTRACTION_GATE_BATCH"] = old_batch
    return mem


# --- classify_turn: greedy pass-through ---


@pytest.mark.parametrize(
    "text",
    [
        "Hi!",
        "thanks",
        "ok",
        "yes please",
        "sounds good",
        "see you later",
        "haha lol",
        "no worries",
        "got it",
        "me too",
        "",
        "   ",
        "🎉🎉",
        "?!.",
    ],
)
def test_chatter_skips(text):
    assert classify_turn(text) is Verdict.SKIP


@pytest.mark.parametrize(
    "text",
    [
        # Unsure -> PASS (the greedy rule)
        "I'm thinking about maybe getting a dog sometime",
        "My sister called today",
        "The weather has been strange lately",
        # Digits are never skipped: a date, dose, or version may be a fact
        "ok 7",
        "nice 3.2 release",
        # Length is never skipped: a fact may hide after a greeting
        "hi! so I finally told my boss about the move to Berlin last week",
        # Path and filename shapes are CRITICAL, not just PASS
        "look at src/nmafc/wrapper.py",
        "the bug is in configs/default.toml",
        # Critical markers beat chatter-shaped brevity
        "remember I prefer tea",
        "don't forget the appointment on Tuesday",
        "I'm allergic to peanuts",
        "I switched from Slack to Discord",
        "we decided on the second option",
    ],
)
def test_unsure_or_critical_never_skips(text):
    assert classify_turn(text) is not Verdict.SKIP


def test_critical_beats_chatter_word_overlap():
    # "ok" alone skips; "ok but remember X" is critical.
    assert classify_turn("ok remember the dentist friday") is Verdict.CRITICAL


def test_verdict_order_critical_first():
    assert classify_turn("remember this: src/a/b.py") is Verdict.CRITICAL


# --- TurnQueue mechanics ---


def test_queue_cap_signals_flush():
    q = TurnQueue(cap=3)
    assert q.add("a", None) is False
    assert q.add("b", None) is False
    assert q.add("c", None) is True  # cap hit -> caller flushes
    assert len(q) == 3


def test_drain_empties_and_restore_prepends():
    q = TurnQueue(cap=8)
    q.add("a", None)
    q.add("b", None)
    batch = q.drain()
    assert [t[0] for t in batch] == ["a", "b"]
    assert len(q) == 0
    q.add("c", None)
    q.restore(batch)
    assert [t[0] for t in q.drain()] == ["a", "b", "c"]


def test_batch_text_joins_blank_line():
    assert batch_text([("a", None), ("b", None)]) == "a\n\nb"


# --- remember() with the gate ON ---


def test_skip_turn_costs_no_call_and_no_turn(config):
    llm = MockLLMProvider()
    mem = _memory(config, llm, gate=True)
    try:
        result = asyncio.run(mem.remember(
            [{"role": "user", "content": "thanks!"}]))
        assert llm.call_count == 0
        assert result.updates_ingested == 0
        assert result.queued is False
        assert mem.current_turn == 0
        assert len(mem._pending_extractions) == 0
    finally:
        mem.close()


def test_critical_turn_extracts_per_turn(config):
    llm = MockLLMProvider()
    llm.add_response("", [_fact("I'm allergic to peanuts", "user_allergy")])
    mem = _memory(config, llm, gate=True)
    try:
        result = asyncio.run(mem.remember(
            [{"role": "user", "content": "oh and remember I'm allergic to peanuts"}]))
        assert llm.call_count == 1
        assert result.updates_ingested == 1
        assert result.queued is False
        assert mem.current_turn == 1
    finally:
        mem.close()


def test_pass_turn_queues_and_flush_batches_one_call(config):
    llm = MockLLMProvider()
    llm.add_response("", [
        _fact("My sister is called Amy", "user_sister_name"),
    ])
    mem = _memory(config, llm, gate=True)
    try:
        r1 = asyncio.run(mem.remember(
            [{"role": "user", "content": "My sister called today"}]))
        assert r1.queued is True
        assert llm.call_count == 0
        assert mem.current_turn == 0

        result = asyncio.run(mem.flush_pending_extraction())
        assert llm.call_count == 1
        # One call carries both texts
        assert "sister" in llm.seen_user_msgs[0]
        assert result.updates_ingested == 1
        assert mem.current_turn == 1

        # Second flush with an empty queue is a free no-op
        again = asyncio.run(mem.flush_pending_extraction())
        assert llm.call_count == 1
        assert again.updates_ingested == 0
    finally:
        mem.close()


def test_empty_batch_yields_no_turn(config):
    llm = MockLLMProvider()
    llm.add_response("", [])  # extractor finds nothing
    mem = _memory(config, llm, gate=True)
    try:
        asyncio.run(mem.remember(
            [{"role": "user", "content": "The weather has been strange lately"}]))
        result = asyncio.run(mem.flush_pending_extraction())
        assert result.updates_ingested == 0
        assert mem.current_turn == 0
    finally:
        mem.close()


def test_queue_cap_force_flushes(config):
    llm = MockLLMProvider()
    llm.add_response("", [_fact("fact one", "e1")])
    llm.add_response("", [_fact("fact two", "e2")])
    mem = _memory(config, llm, gate=True, batch=2)
    try:
        asyncio.run(mem.remember([{"role": "user", "content": "first passing turn"}]))
        assert llm.call_count == 0  # one queued, under the cap
        asyncio.run(mem.remember([{"role": "user", "content": "second passing turn"}]))
        assert llm.call_count == 1  # cap hit -> auto-flush fired
        assert mem.current_turn == 1
    finally:
        mem.close()


def test_failed_flush_restores_batch(config):
    class FailingThenGood(MockLLMProvider):
        async def chat_with_extraction(self, messages, system_prompt):
            if self.call_count == 0:
                self.call_count += 1
                raise RuntimeError("provider down")
            return await super().chat_with_extraction(messages, system_prompt)

    llm = FailingThenGood()
    llm.add_response("", [_fact("recovered fact", "e1")])
    mem = _memory(config, llm, gate=True)
    try:
        asyncio.run(mem.remember(
            [{"role": "user", "content": "My neighbour has a new car"}]))
        with pytest.raises(RuntimeError):
            asyncio.run(mem.flush_pending_extraction())
        assert len(mem._pending_extractions) == 1  # batch restored, not lost
        result = asyncio.run(mem.flush_pending_extraction())
        assert result.updates_ingested == 1
    finally:
        mem.close()


def test_close_flushes_pending_queue(config):
    llm = MockLLMProvider()
    llm.add_response("", [_fact("fact from close", "e1")])
    mem = _memory(config, llm, gate=True)
    asyncio.run(mem.remember(
        [{"role": "user", "content": "My cousin plays in a band"}]))
    assert llm.call_count == 0
    mem.close()
    assert llm.call_count == 1


def test_gate_off_is_unchanged(config):
    llm = MockLLMProvider()
    llm.add_response("", [_fact("chatter still extracts", "e1")])
    mem = _memory(config, llm, gate=False)
    try:
        result = asyncio.run(mem.remember([{"role": "user", "content": "thanks!"}]))
        assert llm.call_count == 1  # ungated: chatter pays the call
        assert result.updates_ingested == 1
        assert result.queued is False
    finally:
        mem.close()


def test_dated_pass_turn_extracts_now(config):
    # occurred_at is stamped at ingest; a queued turn would be filed under
    # the flush's date, so dated turns bypass the queue.
    llm = MockLLMProvider()
    llm.add_response("", [_fact("dated fact", "e1")])
    mem = _memory(config, llm, gate=True)
    try:
        result = asyncio.run(mem.remember(
            [{"role": "user", "content": "My sister called today"}],
            occurred_at="8 May 2023",
        ))
        assert llm.call_count == 1
        assert result.queued is False
        assert result.updates_ingested == 1
    finally:
        mem.close()
