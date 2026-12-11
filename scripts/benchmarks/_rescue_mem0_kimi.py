"""Rescue the mem0-Kimi-K2.6 blanks and fill the missing q0 verdict.

  1. Re-answer the 3 rows with empty predictions (q61, q144, q182) against a
     fresh COPY of the Azure run's store — mem0's answer path is search-only,
     but the standing rule is that nothing ever touches the ingested store.
  2. q0 came from the ingest smoke run with no judge verdict; judge it (and
     the rescued rows) with the same deepseek cross-judge as the rest.

Patches rows_mem0-Kimi-K2.6.json in place; the splinter files it was merged
from stay untouched on disk as the backup.
"""
import asyncio
import json
import os
import shutil
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"C:\nmafc_vs_backboard\nmafc\src")
sys.path.insert(0, r"C:\nmafc_vs_backboard\nmafc")

from dotenv import load_dotenv

load_dotenv(r"C:\nmafc_vs_backboard\nmafc\.env")
os.environ.setdefault("NMAFC_LLM_MAX_TOKENS", "16384")

from nmafc.integration.factory import create_llm_provider
from scripts.benchmarks.arms.mem0_local import Mem0Arm
from scripts.benchmarks.evaluation.f1_score import compute_f1
from scripts.benchmarks.evaluation.llm_judge import judge_batch

BASE = r"C:\nmafc_vs_backboard\nmafc\scripts\benchmarks\results\vs_backboard"
ROWS = f"{BASE}\\rows_mem0-Kimi-K2.6.json"
STORE_SRC = f"{BASE}\\mem0_stores\\Kimi-K2.6\\t200\\conv-26"
STORE_COPY = f"{BASE}\\mem0_rescue_store_kimi"
JUDGE = "deepseek/deepseek-chat-v3.1"
BRAIN = "Kimi-K2.6"   # azure_v1 id, same brain the column was answered with


async def main() -> None:
    data = json.load(open(ROWS, encoding="utf-8"))
    rows = data["rows"]
    targets = [i for i, r in enumerate(rows)
               if not (r.get("predicted") or "").strip()
               or r.get("judge_correct") is None]
    print(f"rows: {len(rows)}, to fix: {targets}")

    shutil.rmtree(STORE_COPY, ignore_errors=True)
    shutil.copytree(STORE_SRC, STORE_COPY)
    print("fresh store copy ready")

    llm = create_llm_provider(f"azure_v1/{BRAIN}")
    arm = Mem0Arm(model_id=BRAIN, llm_provider=llm, store_dir=STORE_COPY)

    need_judge = []
    for i in targets:
        r = rows[i]
        if not (r.get("predicted") or "").strip():
            resp = await arm.answer_question(r["question"])
            r["predicted"] = resp.answer
            r["latency_ms"] = resp.latency_ms
            r["context_tokens"] = resp.context_tokens
            r["f1"] = compute_f1(resp.answer, r["gold_answer"])
            print(f"  rescued q{i}: {r['question'][:50]!r} "
                  f"-> {resp.answer[:60]!r}", flush=True)
        need_judge.append(r)

    still_empty = [i for i in targets
                   if not (rows[i].get("predicted") or "").strip()]
    print(f"still empty after retry: {still_empty}")

    judge_llm = create_llm_provider(f"openrouter/{JUDGE}")
    verdicts = await judge_batch(
        items=[{"question": r["question"], "predicted": r["predicted"],
                "gold_answer": r["gold_answer"]} for r in need_judge],
        judge_provider=judge_llm, concurrency=4,
        on_progress=lambda d, t: print(f"  judged {d}/{t}"))
    for r, v in zip(need_judge, verdicts):
        r["judge_correct"] = v.correct if v is not None else None

    judged = [r for r in rows if r.get("judge_correct") is not None]
    acc = sum(1 for r in judged if r["judge_correct"]) / len(judged)
    f1 = sum(r["f1"] for r in rows) / len(rows)
    print(f"FINAL mem0-Kimi-K2.6: judge {acc:.4f} "
          f"({sum(1 for r in judged if r['judge_correct'])}/{len(judged)}), "
          f"f1 {f1:.4f}")

    json.dump(data, open(ROWS, "w", encoding="utf-8"), indent=2)
    print(f"written: {ROWS}")


asyncio.run(main())
