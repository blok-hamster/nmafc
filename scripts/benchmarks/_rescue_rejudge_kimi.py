"""Rescue + cross-re-judge the nmafc-kimi rows.

Two fixes in one pass:
  1. Re-answer the 9 rows whose predicted answer is empty (OpenRouter
     200-with-empty-content bug) against a fresh COPY of the kimi run's
     store — answer-time LTP reinforcement mutates, so the original
     (pt0idiuj) is never touched.
  2. The run's judge column came from kimi grading kimi (single-model run,
     self-judge default). Re-judge every row with deepseek so the number is
     comparable with the other cross-judged arms.

Writes rows_neuromorphic-kimi-k2.6-rescued.json; the original rows file is
never touched.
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
os.environ["NMAFC_EMBEDDING_DIM"] = "384"
os.environ.setdefault("NMAFC_LLM_MAX_TOKENS", "16384")

from nmafc.integration.factory import create_embedding_provider, create_llm_provider
from scripts.benchmarks.arms.neuromorphic import NeuromorphicArm
from scripts.benchmarks.evaluation.f1_score import compute_f1
from scripts.benchmarks.evaluation.llm_judge import judge_batch

BASE = r"C:\nmafc_vs_backboard\nmafc\scripts\benchmarks\results\vs_backboard"
SRC_ROWS = f"{BASE}\\rows_neuromorphic-kimi-k2.6.json"
OUT_ROWS = f"{BASE}\\rows_neuromorphic-kimi-k2.6-rescued.json"
STORE_SRC = os.path.join(os.environ["TEMP"], "nmafc_bench_neuro_pt0idiuj")
STORE_COPY = f"{BASE}\\nmafc_rescue_store_kimi"
JUDGE = "deepseek/deepseek-chat-v3.1"      # cross-judge: not the brain
BRAIN = "moonshotai/kimi-k2.6"


async def main() -> None:
    data = json.load(open(SRC_ROWS, encoding="utf-8"))
    rows = data["rows"]
    targets = [r for r in rows if not (r.get("predicted") or "").strip()
               and not r.get("error")]
    print(f"rows: {len(rows)}, empty to rescue: {len(targets)}")

    shutil.rmtree(STORE_COPY, ignore_errors=True)
    shutil.copytree(STORE_SRC, STORE_COPY)
    print("fresh store copy ready")

    llm = create_llm_provider(f"openrouter/{BRAIN}")
    arm = NeuromorphicArm(llm_provider=llm,
                          embedding_provider=create_embedding_provider(
                              "fastembed/BAAI/bge-small-en-v1.5"),
                          storage_dir=STORE_COPY)

    fixed = []
    for r in targets:
        resp = await arm.answer_question(r["question"])
        r["predicted"] = resp.answer
        r["latency_ms"] = resp.latency_ms
        r["context_tokens"] = resp.context_tokens
        r["f1"] = compute_f1(resp.answer, r["gold_answer"])
        fixed.append(r)
        print(f"  rescued: {r['question'][:50]!r} -> {resp.answer[:50]!r}",
              flush=True)

    still_empty = sum(1 for r in fixed if not (r["predicted"] or "").strip())
    print(f"still empty after retry: {still_empty}")

    # cross-judge EVERY row with deepseek, discarding the self-judged column
    judge_llm = create_llm_provider(f"openrouter/{JUDGE}")
    verdicts = await judge_batch(
        items=[{"question": r["question"], "predicted": r["predicted"],
                "gold_answer": r["gold_answer"]} for r in rows],
        judge_provider=judge_llm, concurrency=8,
        on_progress=lambda d, t: print(f"  judged {d}/{t}"))
    for r, v in zip(rows, verdicts):
        r["judge_correct"] = v.correct if v is not None else None

    judged = [r for r in rows if r.get("judge_correct") is not None]
    acc = sum(1 for r in judged if r["judge_correct"]) / len(judged)
    f1 = sum(r["f1"] for r in rows) / len(rows)
    print(f"RESCUED+CROSS-JUDGED SUMMARY: judge {acc:.4f} "
          f"({sum(1 for r in judged if r['judge_correct'])}/{len(judged)}), "
          f"f1 {f1:.4f}")

    data["rows"] = rows
    json.dump(data, open(OUT_ROWS, "w", encoding="utf-8"), indent=2)
    print(f"written: {OUT_ROWS}")


asyncio.run(main())
