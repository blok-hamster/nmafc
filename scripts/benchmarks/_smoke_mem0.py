"""Standalone mem0 arm smoke: 2 exchanges in, 1 question out."""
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
    arm = Mem0Arm(model_id="deepseek/deepseek-chat-v3.1", llm_provider=llm,
                  store_dir=os.path.join("scripts", "benchmarks", "results",
                                         "vs_backboard", "mem0_stores",
                                         "_smoke"))
    await arm.ingest_conversation(TURNS)
    print("ingested", len(TURNS), "turns")
    hits = arm._memory.search("What is the name of Sam's dog?",
                              filters={"user_id": arm._user_id}, limit=20)
    print("raw search hits:", hits)
    all_mem = arm._memory.get_all(filters={"user_id": arm._user_id})
    print("all memories:", all_mem)
    resp = await arm.answer_question("What is the name of Sam's dog?")
    # reproduce the answer call raw, to see what strip_answer receives
    raw = await arm._llm.chat(
        messages=[{"role": "user", "content": "What is the name of Sam's dog?"}],
        system_prompt="You have facts. Answer briefly.")
    print("raw llm reply:", repr(raw))
    print("answer:", repr(resp.answer))
    print("latency_ms:", round(resp.latency_ms), "context_tokens:",
          resp.context_tokens)
    print("metrics count:", arm.metrics.count)


asyncio.run(main())
