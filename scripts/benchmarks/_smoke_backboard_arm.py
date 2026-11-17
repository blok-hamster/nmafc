"""Standalone backboard arm smoke: free-credit path only (send_to_llm=False).

Checks: assistant creation, thread creation, ingest without LLM chat,
retrieval-only question returning memories, answer via our own LLM.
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

from nmafc.integration.factory import create_llm_provider
from scripts.benchmarks.arms.backboard import BackboardArm

TURNS = [
    {"role": "user", "speaker": "Sam",
     "content": "I adopted a golden retriever named Biscuit last March."},
    {"role": "assistant", "speaker": "Alex",
     "content": "Cute! How is Biscuit settling in?"},
    {"role": "user", "speaker": "Sam",
     "content": "Great — we walk him every morning before work."},
]


async def main() -> None:
    llm = create_llm_provider("openrouter/deepseek/deepseek-chat-v3.1")
    arm = BackboardArm(model_id="deepseek/deepseek-chat-v3.1",
                       llm_provider=llm)
    await arm.ingest_conversation(TURNS)
    print("ingested", len(TURNS), "turns; memory_ops:", arm.memory_ops)
    resp = await arm.answer_question("What is the name of Sam's dog?")
    print("answer:", repr(resp.answer))
    print("context_tokens:", resp.context_tokens,
          "latency_ms:", round(resp.latency_ms))
    print("cost:", arm.cost_summary())


asyncio.run(main())
