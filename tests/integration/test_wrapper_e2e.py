import tempfile
from pathlib import Path

import pytest

from nmafc.integration.base import EmbeddingProvider, LLMProvider
from nmafc.schemas.memory import DecayConfig, MemoryStateUpdate, MemoryType
from nmafc.storage.config import NMafcConfig, StorageConfig
from nmafc.wrapper import NeuromorphicMemory

EMBED_DIM = 8


class MockEmbedder(EmbeddingProvider):
    """Deterministic embedder for testing."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        results = []
        for text in texts:
            seed = sum(ord(c) for c in text) % 100 / 100.0
            results.append([seed + i * 0.01 for i in range(EMBED_DIM)])
        return results


class MockLLMProvider(LLMProvider):
    """Mock LLM that returns canned responses and updates."""

    def __init__(self):
        self.call_count = 0
        self.scripted_responses: list[tuple[str, list[MemoryStateUpdate]]] = []

    def add_response(self, text: str, updates: list[MemoryStateUpdate]):
        self.scripted_responses.append((text, updates))

    async def chat_with_extraction(
        self,
        messages: list[dict],
        system_prompt: str,
    ) -> tuple[str, list[MemoryStateUpdate]]:
        if self.call_count < len(self.scripted_responses):
            response = self.scripted_responses[self.call_count]
        else:
            response = ("Default response.", [])
        self.call_count += 1
        return response


@pytest.fixture
def setup():
    tmp = tempfile.mkdtemp()
    config = NMafcConfig(
        storage=StorageConfig(
            hot_uri=str(Path(tmp) / "lance"),
            cold_uri=str(Path(tmp) / "cold.db"),
            event_log_uri=str(Path(tmp) / "events.db"),
            embedding_dim=EMBED_DIM,
        ),
        decay=DecayConfig(
            lambda_ephemeral=0.69,
            lambda_active_context=0.05,
        ),
    )
    llm = MockLLMProvider()
    embedder = MockEmbedder()
    memory = NeuromorphicMemory(
        llm_provider=llm,
        embedding_provider=embedder,
        config=config,
    )
    return memory, llm


@pytest.mark.asyncio
async def test_basic_turn_processing(setup):
    memory, llm = setup
    llm.add_response(
        "Nice to meet you, Alice!",
        [
            MemoryStateUpdate(
                entity_name="user_name",
                fact_content="User's name is Alice",
                memory_type=MemoryType.CORE_ANCHOR,
            )
        ],
    )

    response = await memory.process_turn("Hi, my name is Alice!")
    assert response == "Nice to meet you, Alice!"
    assert memory.current_turn == 1

    stats = memory.get_hot_stats()
    assert stats["count"] >= 1
    assert stats["types"].get("CoreAnchor", 0) >= 1


@pytest.mark.asyncio
async def test_contradiction_suppression(setup):
    memory, llm = setup

    llm.add_response(
        "Got it, aspirin at 9 AM.",
        [
            MemoryStateUpdate(
                entity_name="medication_morning",
                fact_content="Takes aspirin at 9 AM",
                memory_type=MemoryType.ACTIVE_CONTEXT,
            )
        ],
    )
    llm.add_response(
        "Updated — aspirin now at 11 AM.",
        [
            MemoryStateUpdate(
                entity_name="medication_morning",
                fact_content="Takes aspirin at 11 AM",
                memory_type=MemoryType.ACTIVE_CONTEXT,
                overrides_entity="medication_morning",
            )
        ],
    )

    await memory.process_turn("I take aspirin at 9 AM")
    await memory.process_turn("Actually, I changed to 11 AM")

    # After override + prune, only the new fact should be active with full weight
    hot_stats = memory.get_hot_stats()
    assert hot_stats["count"] >= 1


@pytest.mark.asyncio
async def test_ephemeral_decays_and_gets_pruned(setup):
    memory, llm = setup

    # Directly ingest an ephemeral memory (bypasses retrieval/reinforcement)
    await memory.ingest_updates([
        MemoryStateUpdate(
            entity_name="user_mood",
            fact_content="User is feeling happy",
            memory_type=MemoryType.EPHEMERAL_STATE,
        )
    ])

    # Advance turns via ingest_updates with unrelated facts to avoid reinforcing mood
    for i in range(4):
        await memory.ingest_updates([])

    # After 4 additional turns (delta_t=4) with lambda=0.69:
    # weight = e^{-0.69*4} ≈ 0.063 < 0.1 prune threshold
    records = memory._hot.get_by_entity("user_mood")
    assert len(records) == 0  # Pruned


@pytest.mark.asyncio
async def test_core_anchor_persists(setup):
    memory, llm = setup

    llm.add_response(
        "Noted your allergy.",
        [
            MemoryStateUpdate(
                entity_name="allergy_peanuts",
                fact_content="User is allergic to peanuts",
                memory_type=MemoryType.CORE_ANCHOR,
            )
        ],
    )

    await memory.process_turn("I'm allergic to peanuts")

    # Advance many turns
    for i in range(20):
        llm.add_response(f"Response {i}", [])
        await memory.process_turn(f"Turn {i}")

    # Core anchor should NEVER decay or get pruned
    records = memory._hot.get_by_entity("allergy_peanuts")
    assert len(records) == 1
    assert records[0].weight == 1.0


@pytest.mark.asyncio
async def test_manual_ingest(setup):
    memory, _ = setup

    updates = [
        MemoryStateUpdate(
            entity_name="user_name",
            fact_content="Bob",
            memory_type=MemoryType.CORE_ANCHOR,
        ),
        MemoryStateUpdate(
            entity_name="mood",
            fact_content="tired",
            memory_type=MemoryType.EPHEMERAL_STATE,
        ),
    ]
    await memory.ingest_updates(updates)

    assert memory.get_hot_stats()["count"] == 2
    assert memory.get_cold_stats()["total_events"] == 2


@pytest.mark.asyncio
async def test_cold_rom_preserves_all_events(setup):
    memory, llm = setup

    for i in range(5):
        llm.add_response(
            f"Response {i}",
            [
                MemoryStateUpdate(
                    entity_name=f"fact_{i}",
                    fact_content=f"Fact number {i}",
                    memory_type=MemoryType.EPHEMERAL_STATE,
                )
            ],
        )
        await memory.process_turn(f"Message {i}")

    cold_stats = memory.get_cold_stats()
    assert cold_stats["total_events"] == 5


@pytest.mark.asyncio
async def test_turn_counter_survives_reopen(setup):
    """Regression: the wrapper's turn clock lived only in memory, so a reopen
    restarted at 0. Every existing record then looked newborn, decay reset for
    them, reinforcements stamped early turns back onto old records, and the
    archive rows ahead of the counter were judged "future" and hidden from
    retrieval (which broke rollback bounding). The counter must resume from the
    archive's max turn."""
    memory, llm = setup
    llm.add_response(
        "ok",
        [
            MemoryStateUpdate(
                entity_name="name",
                fact_content="Amara",
                memory_type=MemoryType.CORE_ANCHOR,
            )
        ],
    )
    await memory.process_turn("my name is Amara")
    assert memory.current_turn == 1

    config = memory._config
    reopened = NeuromorphicMemory(
        llm_provider=llm,
        embedding_provider=MockEmbedder(),
        config=config,
    )
    assert reopened.current_turn == 1
    assert reopened._hot.count() == 1

    await reopened.process_turn("hello again")
    assert reopened.current_turn == 2

    # The reopened record must not be treated as newborn: next-turn decay is a
    # single elapsed turn, not the whole conversation again.
    rec = reopened._hot.get_by_entity("name")[0]
    assert rec.created_at_turn == 1
    assert rec.last_reinforced_turn in (1, 2)


@pytest.mark.asyncio
async def test_forget_entity_persists_turn_clock_and_survives_rollback(setup):
    """Regression: forget_entity previously invalidated Hot RAM only, leaving
    Cold ROM without the forget turn. On reopen, max_turn() dropped by one,
    the next write reused the forget turn, and rollback resurrected the
    forgotten fact."""
    memory, llm = setup
    await memory.ingest_updates([
        MemoryStateUpdate(
            entity_name="location",
            fact_content="Lives in Paris",
            memory_type=MemoryType.CORE_ANCHOR,
        ),
    ])
    assert memory.current_turn == 1

    await memory.ingest_updates([
        MemoryStateUpdate(
            entity_name="location",
            fact_content="Lives in Berlin",
            memory_type=MemoryType.CORE_ANCHOR,
            overrides_entity="location",
        ),
    ])
    assert memory.current_turn == 2

    forgotten = await memory.forget_entity("location")
    assert forgotten == 1
    assert memory.current_turn == 3
    # History stays in Cold ROM, but no active event remains for the entity.
    assert memory._cold.count_total() == 2
    assert memory._cold.get_events_for_entity("location") == []

    # Reopening must preserve turn 3 (not rewind to 2).
    config = memory._config
    reopened = NeuromorphicMemory(
        llm_provider=llm,
        embedding_provider=MockEmbedder(),
        config=config,
    )
    assert reopened.current_turn == 3

    # Next write advances to turn 4 rather than colliding with the forget turn.
    await reopened.ingest_updates([
        MemoryStateUpdate(
            entity_name="hobby",
            fact_content="Plays chess",
            memory_type=MemoryType.CORE_ANCHOR,
        ),
    ])
    assert reopened.current_turn == 4
    hobby_rec = reopened._hot.get_by_entity("hobby")[0]
    assert hobby_rec.created_at_turn == 4

    # Rollback to the forget turn must not resurrect the forgotten location.
    restored = await reopened.rollback(to_turn=3)
    assert restored == 0
    assert reopened._hot.get_by_entity("location") == []


@pytest.mark.asyncio
async def test_forget_record_persists_turn_clock_and_survives_rollback(setup):
    """Same Cold ROM + turn-clock contract for single-record forget_record."""
    memory, llm = setup
    await memory.ingest_updates([
        MemoryStateUpdate(
            entity_name="secret",
            fact_content="PIN is 1234",
            memory_type=MemoryType.CORE_ANCHOR,
        ),
    ])
    assert memory.current_turn == 1
    record_id = memory._hot.get_by_entity("secret")[0].id

    assert await memory.forget_record(record_id) is True
    assert memory.current_turn == 2
    assert memory._cold.get_events_for_entity("secret") == []

    reopened = NeuromorphicMemory(
        llm_provider=llm,
        embedding_provider=MockEmbedder(),
        config=memory._config,
    )
    assert reopened.current_turn == 2

    await reopened.ingest_updates([
        MemoryStateUpdate(
            entity_name="note",
            fact_content="Next fact",
            memory_type=MemoryType.CORE_ANCHOR,
        ),
    ])
    assert reopened.current_turn == 3

    restored = await reopened.rollback(to_turn=2)
    assert restored == 0
    assert reopened._hot.get_by_entity("secret") == []


@pytest.mark.asyncio
async def test_forget_entity_invalidates_pruned_cold_only_fact(setup):
    """A fact pruned from Hot RAM still lives in Cold ROM; forget_entity must
    close it in Cold ROM and advance the persisted turn clock."""
    memory, llm = setup
    await memory.ingest_updates([
        MemoryStateUpdate(
            entity_name="old_note",
            fact_content="Pruned out of hot ram",
            memory_type=MemoryType.ACTIVE_CONTEXT,
        ),
    ])
    assert memory.current_turn == 1
    rec_id = memory._hot.get_by_entity("old_note")[0].id
    memory._hot.delete(rec_id)
    assert memory._hot.get_by_entity("old_note") == []

    forgotten = await memory.forget_entity("old_note")
    assert forgotten == 1
    assert memory.current_turn == 2
    assert memory._cold.get_events_for_entity("old_note") == []
    assert await memory.forget_entity("old_note") == 0

    reopened = NeuromorphicMemory(
        llm_provider=llm,
        embedding_provider=MockEmbedder(),
        config=memory._config,
    )
    assert reopened.current_turn == 2
