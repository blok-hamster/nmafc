"""Cross-re-judge the mem0 v3 rows with the SAME judge NMAFC used (Kimi-K2.6).

The v3 run answers AND judges with DeepSeek-V4-Pro (self-judge). Our NMAFC
full run was judged by Kimi-K2.6. Self-judging is systematically generous,
so before comparing 63.7% (partial, self-judged) vs 57.3% (full, Kimi),
re-judge mem0's saved answers under Kimi. Answers are never re-generated —
only scored. Writes rows_mem0-DeepSeek-V4-Pro-kimi-judged.json; the
original rows file is never touched.
"""
import asyncio
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"C:\nmafc_vs_backboard\nmafc\src")
sys.path.insert(0, r"C:\nmafc_vs_backboard\nmafc")

from dotenv import load_dotenv
load_dotenv(r"C:\nmafc_vs_backboard\nmafc\.env")

from nmafc.integration.factory import create_llm_provider
from scripts.benchmarks.evaluation.llm_judge import judge_batch

BASE = r"C:\nmafc_vs_backboard\nmafc\scripts\benchmarks\results\locomo_full_mem0_v3"
SRC_ROWS = f"{BASE}\\checkpoint_mem0-DeepSeek-V4-Pro.json"
OUT_ROWS = f"{BASE}\\rows_mem0-DeepSeek-V4-Pro-kimi-judged.json"
JUDGE = "azure_v1/Kimi-K2.6"   # same judge as the NMAFC full run


async def main() -> None:
    cp = json.load(open(SRC_ROWS, encoding="utf-8"))
    rows = cp["rows"]
    print(f"re-judging {len(rows)} mem0 rows with {JUDGE}")

    judge_llm = create_llm_provider(JUDGE)
    verdicts = await judge_batch(
        items=[{"question": r["question"], "predicted": r["predicted"],
                "gold_answer": r["gold_answer"]} for r in rows],
        judge_provider=judge_llm, concurrency=8,
        on_progress=lambda d, t: print(f"  judged {d}/{t}"))

    for r, v in zip(rows, verdicts):
        r["judge_correct_kimi"] = v.correct if v is not None else None

    judged = [r for r in rows if r.get("judge_correct_kimi") is not None]
    n = sum(1 for r in judged if r["judge_correct_kimi"])
    print(f"KIMI-JUDGED SUMMARY: {n}/{len(judged)} = {n/len(judged)*100:.1f}%")

    # per-category, to see where the temporal claim stands
    from collections import defaultdict
    by = defaultdict(lambda: [0, 0])
    for r in judged:
        by[r.get("category", "?")][1] += 1
        if r["judge_correct_kimi"]:
            by[r.get("category", "?")][0] += 1
    for c, (k, t) in sorted(by.items()):
        print(f"  {c:12s} {k:3d}/{t:3d} = {k/t*100:.1f}%")

    json.dump({"rows": rows}, open(OUT_ROWS, "w", encoding="utf-8"), indent=2)
    print(f"written: {OUT_ROWS}")


asyncio.run(main())
