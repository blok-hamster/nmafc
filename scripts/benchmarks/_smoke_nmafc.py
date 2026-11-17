"""Standalone neuromorphic arm smoke on the fastembed embedder.

The dev .env's azure embedding route is dead (401), so the benchmark runs
both memory arms on local fastembed/BAAI/bge-small-en-v1.5 — this checks the
nmafc side accepts it and can ingest + answer.
"""
import asyncio
import os
import sys

sys.path.insert(0, "src")
sys.path.insert(0, ".")

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from nmafc.integration.factory import (
    create_embedding_provider,
    create_llm_provider,
)
from scripts.benchmarks.arms.neuromorphic import NeuromorphicArm

TURNS = [
    {"role": "user", "speaker": "Sam",
     "content": "I adopted a golden retriever named Biscuit last March."},
    {"role": "assistant", "speaker": "Alex",
     "content": "Cute! How is Biscuit settling in?"},
    {"role": "user", "speaker": "Sam",
     "content": "Great — we walk him every morning before work."},
]


async def main() -> None:
    os.environ["NMAFC_EMBEDDING_DIM"] = "384"  # fastembed bge-small dims
    llm = create_llm_provider("openrouter/deepseek/deepseek-chat-v3.1")
    embedder = create_embedding_provider("fastembed/BAAI/bge-small-en-v1.5")
    store = os.path.join("scripts", "benchmarks", "results", "vs_backboard",
                         "nmafc_stores", "_smoke")
    arm = NeuromorphicArm(llm_provider=llm, embedding_provider=embedder,
                          storage_dir=store)
    await arm.ingest_conversation(TURNS)
    print("ingested", len(TURNS), "turns")
    resp = await arm.answer_question("What is the name of Sam's dog?")
    print("answer:", repr(resp.answer))
    print("latency_ms:", round(resp.latency_ms), "context_tokens:",
          resp.context_tokens)


asyncio.run(main())
