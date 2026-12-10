"""2-call smoke test of the backboard API assumptions, nothing more.

Prints field NAMES and small scalar values only — never the API key.
Run:  python scripts/benchmarks/_smoke_backboard_api.py
"""
from __future__ import annotations

import asyncio
import os
import sys

import httpx

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

URL = "https://app.backboard.io/api/threads/messages"


async def main() -> None:
    key = os.environ.get("BACKBOARD_API_KEY", "")
    if not key:
        sys.exit("BACKBOARD_API_KEY not set")
    headers = {"X-API-Key": key, "Content-Type": "application/json"}

    async with httpx.AsyncClient(timeout=180) as c:
        # call 1: ingest one exchange, memory Pro Auto
        r1 = await c.post(URL, headers=headers, json={
            "content": "Sam: I adopted a golden retriever named Biscuit last "
                       "March and we walk him every morning.",
            "llm_provider": "openrouter",
            "model_name": "deepseek/deepseek-chat-v3.1",
            "stream": False,
            "memory_pro": "Auto",
        })
        print("ingest status:", r1.status_code)
        d1 = r1.json() if r1.status_code == 200 else {}
        print("ingest keys:", sorted(d1.keys()))
        print("thread_id present:", bool(d1.get("thread_id")))
        print("content:", repr((d1.get("content") or "")[:120]))
        for k in ("input_tokens", "output_tokens", "total_tokens",
                  "cost_usd", "memory_operation_id", "context_usage"):
            v = d1.get(k)
            if v is not None:
                print(f"  {k} = {v}")

        # call 2: question on the same thread, memory Pro Readonly
        body2 = {
            "content": "What is the name of Sam's dog?",
            "llm_provider": "openrouter",
            "model_name": "deepseek/deepseek-chat-v3.1",
            "stream": False,
            "memory_pro": "Readonly",
            "system_prompt": "Answer with the bare short answer only.",
        }
        if d1.get("thread_id"):
            body2["thread_id"] = d1["thread_id"]
        r2 = await c.post(URL, headers=headers, json=body2)
        print("\nquestion status:", r2.status_code)
        d2 = r2.json() if r2.status_code == 200 else {}
        print("question keys:", sorted(d2.keys()))
        print("content:", repr((d2.get("content") or "")[:200]))
        for k in ("input_tokens", "output_tokens", "total_tokens",
                  "cost_usd", "context_usage"):
            v = d2.get(k)
            if v is not None:
                print(f"  {k} = {v}")

        # call 3 (cheap): same question but WITHOUT thread continuity, to see
        # whether a fresh thread answers from long-term memory or nothing.
        body3 = dict(body2)
        body3.pop("thread_id", None)
        r3 = await c.post(URL, headers=headers, json=body3)
        print("\nfresh-thread question status:", r3.status_code)
        d3 = r3.json() if r3.status_code == 200 else {}
        print("content:", repr((d3.get("content") or "")[:200]))


if __name__ == "__main__":
    asyncio.run(main())
