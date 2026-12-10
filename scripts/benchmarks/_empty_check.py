import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = r"C:\nmafc_vs_backboard\nmafc\scripts\benchmarks\results\vs_backboard"
for f in ("backboard-deepseek-chat-v3.1", "mem0-deepseek-chat-v3.1",
          "neuromorphic-deepseek-chat-v3.1", "neuromorphic-slim-deepseek-chat-v3.1"):
    d = json.load(open(f"{BASE}\\rows_{f}.json", encoding="utf-8"))
    rows = d["rows"]
    empty = [r for r in rows if not (r.get("predicted") or "").strip()]
    judged_empty_right = sum(1 for r in empty if r.get("judge_correct"))
    print(f"{f}: empty {len(empty)}/{len(rows)}  (of which judged correct: {judged_empty_right})")
    if empty:
        r = empty[0]
        print(f"   e.g. Q: {r['question'][:70]}  gold: {r['gold_answer'][:50]}")
