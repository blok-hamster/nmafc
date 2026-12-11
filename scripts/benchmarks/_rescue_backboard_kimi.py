"""Rescue backboard-kimi's empty-answer rows.

The backboard-kimi run left 18 rows whose predicted answer is empty (the
OpenRouter 200-with-empty-content bug). The thread (366d4544...) still holds
the full ingested history on backboard's side, so the rescue re-posts the 18
questions (Readonly mode — no memory writes) and generates the answers with
Azure Kimi-K2.6 (same model version as the run's moonshotai/kimi-k2.6 brain)
per the user's credit rule: rebuild-type spend goes to Azure, not OpenRouter.

The 18 re-answered rows are re-judged by the SAME judge the rest of the
column was graded with (deepseek-chat-v3.1 via OpenRouter, ~18 small calls)
so the column stays internally consistent. Original rows file untouched.
"""
import asyncio
import json
import os
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"C:\nmafc_vs_backboard\nmafc\src")
sys.path.insert(0, r"C:\nmafc_vs_backboard\nmafc")

from dotenv import load_dotenv

load_dotenv(r"C:\nmafc_vs_backboard\nmafc\.env")
os.environ["NMAFC_EMBEDDING_DIM"] = "384"
os.environ.setdefault("NMAFC_LLM_MAX_TOKENS", "16384")

from nmafc.integration.factory import create_llm_provider
from scripts.benchmarks.arms.backboard import BackboardArm
from scripts.benchmarks.evaluation.f1_score import compute_f1
from scripts.benchmarks.evaluation.llm_judge import judge_batch

BASE = r"C:\nmafc_vs_backboard\nmafc\scripts\benchmarks\results\vs_backboard"
SRC_ROWS = f"{BASE}\\rows_backboard-kimi-k2.6.json"
OUT_ROWS = f"{BASE}\\rows_backboard-kimi-k2.6-rescued.json"
KIMI_THREAD_PREFIX = "366d4544"   # kimi run: created 12:54, active to 16:18
BRAIN = "azure_v1/Kimi-K2.6"      # same model version as the run's brain
JUDGE = "deepseek/deepseek-chat-v3.1"  # same judge as the rest of the column


def find_thread_id(prefix: str) -> str:
    req = urllib.request.Request(
        "https://app.backboard.io/api/threads",
        headers={"X-API-Key": os.environ["BACKBOARD_API_KEY"]})
    for t in json.load(urllib.request.urlopen(req, timeout=30)):
        if t["thread_id"].startswith(prefix):
            return t["thread_id"]
    raise RuntimeError(f"no backboard thread starting with {prefix}")


async def main() -> None:
    data = json.load(open(SRC_ROWS, encoding="utf-8"))
    rows = data["rows"]
    targets = [r for r in rows if not (r.get("predicted") or "").strip()
               and not r.get("error")]
    print(f"rows: {len(rows)}, empty to rescue: {len(targets)}")

    arm = BackboardArm(model_id="Kimi-K2.6",
                       llm_provider=create_llm_provider(BRAIN))
    arm._thread_id = find_thread_id(KIMI_THREAD_PREFIX)
    print(f"thread: {arm._thread_id}")

    fixed = []
    for r in targets:
        # transient network errors killed a prior rescue at row 17/18; each
        # row gets its own retry budget so one blip can't lose the batch
        resp = None
        for attempt in range(3):
            try:
                resp = await arm.answer_question(r["question"])
                break
            except Exception as exc:  # noqa: BLE001 - transient connect errs
                print(f"    attempt {attempt + 1}/3 failed: "
                      f"{type(exc).__name__}: {str(exc)[:80]}", flush=True)
        if resp is None:
            print(f"    SKIPPED after 3 attempts: {r['question'][:50]!r}",
                  flush=True)
            continue
        r["predicted"] = resp.answer
        r["latency_ms"] = resp.latency_ms
        r["context_tokens"] = resp.context_tokens
        r["f1"] = compute_f1(resp.answer, r["gold_answer"])
        r["judge_correct"] = None
        fixed.append(r)
        print(f"  rescued: {r['question'][:50]!r} -> {resp.answer[:50]!r}",
              flush=True)

    still_empty = sum(1 for r in fixed if not (r["predicted"] or "").strip())
    print(f"still empty after retry: {still_empty}")

    judge_llm = create_llm_provider(f"openrouter/{JUDGE}")
    verdicts = await judge_batch(
        items=[{"question": r["question"], "predicted": r["predicted"],
                "gold_answer": r["gold_answer"]} for r in fixed],
        judge_provider=judge_llm, concurrency=8,
        on_progress=lambda d, t: print(f"  judged {d}/{t}"))
    for r, v in zip(fixed, verdicts):
        r["judge_correct"] = v.correct if v is not None else None

    judged = [r for r in rows if r.get("judge_correct") is not None]
    acc = sum(1 for r in judged if r["judge_correct"]) / len(judged)
    f1 = sum(r["f1"] for r in rows) / len(rows)
    print(f"RESCUED SUMMARY: judge {acc:.4f} "
          f"({sum(1 for r in judged if r['judge_correct'])}/{len(judged)}), "
          f"f1 {f1:.4f}")

    data["rows"] = rows
    json.dump(data, open(OUT_ROWS, "w", encoding="utf-8"), indent=2)
    print(f"written: {OUT_ROWS}")


asyncio.run(main())
