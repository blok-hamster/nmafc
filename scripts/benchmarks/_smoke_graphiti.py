"""Standalone graphiti arm smoke: 3 exchanges in, 1 question out."""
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
from scripts.benchmarks.arms.graphiti_arm import GraphitiArm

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
    arm = GraphitiArm(model_id="deepseek/deepseek-chat-v3.1",
                      group_id="smoke-test", llm_provider=llm)
    await arm.ingest_conversation(TURNS)
    print("ingested", len(TURNS), "turns")
    resp = await arm.answer_question("What is the name of Sam's dog?")
    print("answer:", repr(resp.answer))
    print("latency_ms:", round(resp.latency_ms), "context_tokens:",
          resp.context_tokens)


asyncio.run(main())
