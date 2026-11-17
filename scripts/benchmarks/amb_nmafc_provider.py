"""AMB memory provider wrapping NMAFC (neuromorphic arm).

Drop this file into the cloned agent-memory-benchmark repo at
src/memory_bench/memory/nmafc.py, then add two lines to
src/memory_bench/memory/__init__.py:

    from .nmafc import NmafcMemoryProvider
    REGISTRY["nmafc"] = NmafcMemoryProvider

Env needed before running:
  NMAFC_REPO = path to the nmafc checkout
               (default C:/nmafc_vs_backboard/nmafc)
  $NMAFC_REPO/.env must hold nmafc's usual keys — ingestion extraction
  calls its LLM via OpenRouter (the only nmafc-side API cost; answering
  and judging are done by the harness's Gemini, not by nmafc).

Design:
- ingest: each Document is one SESSION of one conversation (AMB LoCoMo
  shape: content = JSON-serialized turn list, user_id = sample_id,
  timestamp = session date). Turns are regrouped into the same
  speaker-labelled dated exchanges our own benchmark builds, and pushed
  through the real process_turn pipeline, one store per conversation.
- retrieve: the real router retrieval + format_context, returned as one
  document. The harness's Gemini answers from exactly the context our
  benchmark feeds its brains — same memory layer, their judge.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from ..models import Document
from .base import MemoryProvider

_NMAFC_REPO = Path(os.environ.get("NMAFC_REPO",
                                  r"C:\nmafc_vs_backboard\nmafc"))
if str(_NMAFC_REPO) not in sys.path:
    sys.path.insert(0, str(_NMAFC_REPO))


def _to_exchange_turns(session_turns, timestamp):
    """Map a raw LoCoMo session turn list to the dicts
    arms.base.build_dated_exchanges expects ({role, speaker, content, date})."""
    out = []
    is_user = True
    for t in session_turns:
        if isinstance(t, str):
            t = {"content": t}
        out.append({
            "role": "user" if is_user else "assistant",
            "speaker": t.get("speaker") or t.get("speaker_a") or "A",
            "content": t.get("content") or t.get("text") or "",
            "date": timestamp,
        })
        is_user = not is_user
    return out


class NmafcMemoryProvider(MemoryProvider):
    name = "nmafc"
    description = "NMAFC neuromorphic memory (local store, local embeddings)."
    kind = "local"
    concurrency = 1  # sqlite-backed store, not thread-safe

    def __init__(self) -> None:
        self._arms: dict[str, object] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    def prepare(self, store_dir: Path, unit_ids: set[str] | None = None,
                reset: bool = True) -> None:
        self._store_dir = store_dir / "nmafc_stores"
        self._store_dir.mkdir(parents=True, exist_ok=True)
        # one event loop reused for every async call on this provider
        self._loop = asyncio.new_event_loop()

    def cleanup(self) -> None:
        for arm in self._arms.values():
            try:
                arm._memory.close()
            except Exception:
                pass
        if self._loop:
            self._loop.close()

    def _arm_for(self, user_id: str):
        from dotenv import load_dotenv
        load_dotenv(_NMAFC_REPO / ".env")

        from scripts.benchmarks.arms.neuromorphic import NeuromorphicArm
        if user_id not in self._arms:
            store = self._store_dir / (user_id or "default")
            arm = NeuromorphicArm(llm_provider="openrouter",
                                  embedding_provider="fastembed",
                                  storage_dir=str(store))
            arm.reset()
            self._arms[user_id] = arm
        return self._arms[user_id]

    def ingest(self, documents: list[Document]) -> None:
        from scripts.benchmarks.arms.base import build_dated_exchanges
        for doc in documents:
            arm = self._arm_for(doc.user_id)
            try:
                turns = json.loads(doc.content)
            except (ValueError, TypeError):
                turns = [{"content": doc.content}]
            exchanges = build_dated_exchanges(
                _to_exchange_turns(turns, doc.timestamp))
            for exchange, at in exchanges:
                self._loop.run_until_complete(
                    arm._memory.process_turn(user_msg=exchange,
                                             occurred_at=at))

    def retrieve(self, query: str, k: int = 10, user_id: str | None = None,
                 query_timestamp: str | None = None
                 ) -> tuple[list[Document], dict | None]:
        arm = self._arm_for(user_id)
        retrieved = self._loop.run_until_complete(
            arm._memory._router.retrieve(query,
                                         arm._memory.current_turn + 1))
        context = arm._memory._router.format_context(retrieved, query)
        if not context:
            return [], None
        return [Document(id=f"nmafc::{user_id}::{query[:40]}",
                         content=context)], None
