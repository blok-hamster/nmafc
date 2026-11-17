"""Dump mem0 stored memories for the kimi and deepseek stores."""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import chromadb

BASE = r"C:\nmafc_vs_backboard\nmafc\scripts\benchmarks\results\vs_backboard\mem0_stores"
for label, sub in (("kimi", r"moonshotai_kimi-k2.6\t200\conv-26\chroma"),
                   ("deepseek", r"deepseek_deepseek-chat-v3.1\t200\conv-26\chroma")):
    path = f"{BASE}\\{sub}"
    try:
        client = chromadb.PersistentClient(path=path)
        col = client.get_collection("locomo")
        got = col.get(include=["documents"], limit=40)
        print(f"== {label}: {col.count()} memories ==")
        for doc in got["documents"][:15]:
            print("  -", doc[:110])
    except Exception as e:
        print(f"== {label}: FAILED {e}")
