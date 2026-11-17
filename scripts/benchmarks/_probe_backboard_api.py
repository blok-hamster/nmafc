"""Probe round 2: thread-scoped and memory-operation endpoints."""
import asyncio
import os

import httpx
from dotenv import load_dotenv

load_dotenv()
KEY = os.environ["BACKBOARD_API_KEY"]
H = {"X-API-Key": KEY, "Content-Type": "application/json"}
BASE = "https://app.backboard.io/api"


async def main() -> None:
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.get(BASE + "/threads", headers=H)
        threads = r.json()
        tid = threads[0]["thread_id"] if threads else ""
        print(f"threads: {len(threads)}, first={tid[:8]}...")

        gets = [
            f"/threads/{tid}/memories",
            f"/threads/{tid}/memory",
            f"/threads/{tid}/messages",
            f"/threads/{tid}/state",
            "/memory-operations",
            "/memory_operations",
            "/v1/memories",
            "/v1/memory/search",
        ]
        for path in gets:
            try:
                r = await c.get(BASE + path, headers=H)
                body = r.text[:180].replace("\n", " ")
                print(f"GET {path:34s} -> {r.status_code}  {body}")
            except httpx.HTTPError as e:
                print(f"GET {path:34s} -> ERR {type(e).__name__}")

        posts = [
            (f"/threads/{tid}/memories/search", {"query": "dog"}),
            (f"/threads/{tid}/search", {"query": "dog"}),
            ("/memory/search", {"query": "dog", "thread_id": tid}),
        ]
        for path, payload in posts:
            try:
                r = await c.post(BASE + path, headers=H, json=payload)
                body = r.text[:180].replace("\n", " ")
                print(f"POST {path:34s} -> {r.status_code}  {body}")
            except httpx.HTTPError as e:
                print(f"POST {path:34s} -> ERR {type(e).__name__}")


asyncio.run(main())
