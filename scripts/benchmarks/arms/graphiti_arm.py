"""Graphiti (Zep's OSS engine) benchmark arm.

Graphiti builds a temporal knowledge graph in Neo4j: entity/relationship
extraction per episode, invalidation of stale edges as new facts arrive,
hybrid search (semantic + BM25 + graph distance) at query time. It is the
engine behind Zep Cloud, run here fully locally.

Wiring for a fair comparison with the other arms:

  * LLM — OpenAIGenericClient against OpenRouter, the same model id the
    other arms answer with, so extraction and answering use the same brain.
  * Embedder — fastembed (BAAI/bge-small-en-v1.5, 384 dims), the same local
    embedder the mem0 and neuromorphic arms use, via a direct subclass (no
    HTTP shim needed).
  * Cross-encoder — graphiti's search normally reranks with an LLM or a
    torch BGE model; this arm uses a trivial fastembed cosine-similarity
    ranker instead, keeping reranking local and free.
  * Answer — retrieved graph facts render into the same <FACTS> block and
    SHORT_ANSWER_RULES prompt shape as the other arms.

Isolation: one Neo4j database serves all runs; runs are separated by
group_id ("<model>/<conversation>"), graphiti's multi-tenant key, so a
deepseek run and a kimi run never see each other's graph.

add_episode() is one or more LLM extraction calls per exchange — this is
the expensive arm, roughly the same order as the neuromorphic arm's
extraction. Calls are blocking, so they run in a worker thread.

Secrets: NEO4J_* and OPENROUTER_API_KEY come from the environment (.env),
never printed.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Callable
from datetime import datetime, timedelta

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.embedder.client import EmbedderClient

from ..evaluation.metrics import ArmResponse
from .base import SHORT_ANSWER_RULES, BenchmarkArm, strip_answer

ANSWER_SYSTEM_PROMPT = """You have retrieved facts from a temporal knowledge graph, shown in <FACTS> tags.
Answer the question using these facts. Combine and reason across multiple facts when needed.
Always prefer giving an answer over refusing — if the facts support a reasonable inference, state it directly.""" \
    + SHORT_ANSWER_RULES

RETRIEVAL_TOP_K = 20  # matches the other arms' rerank_top_k default
EPOCH = datetime(2024, 1, 1)  # anchor for undated exchanges


class _FastembedEmbedder(EmbedderClient):
    """Graphiti EmbedderClient over fastembed — same vectors as the other
    arms, no HTTP shim."""

    def __init__(self, model_name: str, dims: int) -> None:
        super().__init__()
        from fastembed import TextEmbedding
        self._model = TextEmbedding(model_name)
        self.embedding_dim = dims

    async def create(self, input_data) -> list[float]:
        # graphiti's search path passes the query as a 1-element list, its
        # episode path as a bare string — accept both.
        if isinstance(input_data, list):
            vecs = await self.create_batch(input_data)
            return vecs[0] if vecs else []
        return (await self.create_batch([input_data]))[0]

    async def create_batch(self, input_data_list: list) -> list[list[float]]:
        docs = [d[0] if isinstance(d, list) and d else d for d in input_data_list]
        return [v.tolist() for v in self._model.embed(list(docs))]


class _FastembedCrossEncoder(CrossEncoderClient):
    """Graphiti CrossEncoderClient as fastembed cosine ranking.

    Graphiti's default rerankers are an LLM call (paid, slow) or a torch
    model (2 GB download). Cosine similarity over the same query/passage
    embeddings is local, free, and consistent with the embedder in use.
    Interface: rank(query, passages) -> [(passage, score)] sorted desc.
    """

    def __init__(self, embedder: _FastembedEmbedder) -> None:
        self._embedder = embedder

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        if not passages:
            return []
        q = await self._embedder.create(query)
        vecs = await self._embedder.create_batch(passages)
        qn = sum(x * x for x in q) ** 0.5 or 1.0
        scored = []
        for p, v in zip(passages, vecs):
            vn = sum(x * x for x in v) ** 0.5 or 1.0
            score = sum(a * b for a, b in zip(q, v)) / (qn * vn)
            scored.append((p, score))
        return scored


class GraphitiArm(BenchmarkArm):
    """Graphiti temporal knowledge graph, local Neo4j, OpenRouter brain."""

    supports_ingest_resume = False

    def __init__(self, model_id: str, group_id: str, llm_provider) -> None:
        super().__init__(name=f"graphiti-{model_id.split('/')[-1]}")
        self._llm = llm_provider
        self._group_id = group_id
        self._graph = self._build_graph(model_id)
        self._sem = asyncio.Semaphore(1)  # graphiti builds are not concurrent-safe
        self._built = False

    def _build_graph(self, model_id: str):
        from graphiti_core import Graphiti
        from graphiti_core.llm_client import LLMConfig
        from graphiti_core.llm_client.openai_generic_client import (
            OpenAIGenericClient,
        )
        config = LLMConfig(
            api_key=os.environ.get("OPENROUTER_API_KEY", ""),
            base_url="https://openrouter.ai/api/v1",
            model=model_id,
            small_model=model_id,
        )
        embedder = _FastembedEmbedder("BAAI/bge-small-en-v1.5", 384)
        return Graphiti(
            uri=os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
            user=os.environ.get("NEO4J_USER", "neo4j"),
            password=os.environ.get("NEO4J_PASSWORD", ""),
            llm_client=OpenAIGenericClient(config=config),
            embedder=embedder,
            cross_encoder=_FastembedCrossEncoder(embedder),
        )

    async def _ensure_indices(self) -> None:
        if not self._built:
            await self._graph.build_indices_and_constraints()
            self._built = True

    @staticmethod
    def _reference_time(index: int, date: str | None) -> datetime:
        if date:
            try:
                return datetime.fromisoformat(str(date).replace("Z", "+00:00"))
            except ValueError:
                pass
        return EPOCH + timedelta(minutes=index)

    async def ingest_conversation(
        self,
        turns: list[dict],
        start_at: int = 0,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> None:
        from graphiti_core.nodes import EpisodeType

        from .base import build_dated_exchanges
        await self._ensure_indices()
        exchanges = build_dated_exchanges(turns)
        async with self._sem:
            for i, (text, date) in enumerate(exchanges):
                if i < start_at:
                    continue
                await self._graph.add_episode(
                    name=f"exchange-{i}",
                    episode_body=text,
                    source=EpisodeType.message,
                    source_description="LoCoMo conversation exchange",
                    reference_time=self._reference_time(i, date),
                    group_id=self._group_id,
                )
                if on_progress:
                    on_progress(i + 1, len(exchanges))

    async def answer_question(self, question: str) -> ArmResponse:
        async with self._sem:
            t0 = time.perf_counter()
            edges = await self._graph.search(
                question, group_ids=[self._group_id],
                num_results=RETRIEVAL_TOP_K)
            lines = []
            for e in edges:
                fact = getattr(e, "fact", None) or str(e)
                if fact:
                    lines.append(f"- {fact}")
            memory_context = "\n".join(lines)
            context_tokens = len(memory_context) // 4

            system = ANSWER_SYSTEM_PROMPT
            if memory_context:
                system += f"\n\n<FACTS>\n{memory_context}\n</FACTS>"

            response_text = await self._llm_chat(question, system)
            latency_ms = (time.perf_counter() - t0) * 1000

        prompt_tokens = (len(system) + len(question)) // 4
        completion_tokens = len(response_text) // 4
        response = ArmResponse(
            answer=strip_answer(response_text.strip()),
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            context_tokens=context_tokens,
        )
        self.metrics.record(response)
        return response

    async def _llm_chat(self, question: str, system: str) -> str:
        """Answer via the same nmafc provider the other arms use."""
        return await self._llm.chat(
            messages=[{"role": "user", "content": question}],
            system_prompt=system,
        )

    def reset(self) -> None:
        # Graph state is grouped by (model, conversation) in Neo4j and is
        # never wiped in place; a rerun reuses the group's episodes.
        pass
