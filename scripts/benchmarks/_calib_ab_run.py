"""A/B the refusal-calibration prompt on copies of the finished kimi store.

Usage: python _calib_ab_run.py control|calib

Both modes answer the same 199 questions, in order, serially, against their
own COPY of the completed nmafc-kimi store (answer-time reinforcement writes
to the copy; the original at %TEMP%\\nmafc_bench_neuro_pt0idiuj is never
touched). The only difference between the two runs is the answer prompt:
NMAFC_REFUSAL_CALIBRATION=1 swaps the blanket never-refuse rule for the
calibrated one (see arms/base.py). Brain = azure_v1/Kimi-K2.6, judge =
deepseek-chat-v3.1 via OpenRouter — the same cross-judge as every other
kimi-half column. The env var MUST be set before the arms module is imported:
the prompt strings are built at import time.
"""
import asyncio
import json
import os
import shutil
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"C:\nmafc_vs_backboard\nmafc\src")
sys.path.insert(0, r"C:\nmafc_vs_backboard\nmafc")

from dotenv import load_dotenv

load_dotenv(r"C:\nmafc_vs_backboard\nmafc\.env")
os.environ["NMAFC_EMBEDDING_DIM"] = "384"
os.environ.setdefault("NMAFC_LLM_MAX_TOKENS", "16384")

MODE = sys.argv[1] if len(sys.argv) > 1 else "control"
if MODE not in ("control", "calib"):
    raise SystemExit("usage: _calib_ab_run.py control|calib")
if MODE == "calib":
    os.environ["NMAFC_REFUSAL_CALIBRATION"] = "1"

from nmafc.integration.factory import create_embedding_provider, create_llm_provider
from scripts.benchmarks.arms.neuromorphic import NeuromorphicArm
from scripts.benchmarks.evaluation.f1_score import compute_f1
from scripts.benchmarks.evaluation.llm_judge import judge_batch
from scripts.benchmarks.resilience import RateLimiter, RetryingLLMProvider

BASE = r"C:\nmafc_vs_backboard\nmafc\scripts\benchmarks\results\vs_backboard"
SRC_ROWS = f"{BASE}\\rows_neuromorphic-kimi-k2.6.json"
STORE_SRC = os.path.join(os.environ["TEMP"], "nmafc_bench_neuro_pt0idiuj")
STORE_COPY = f"{BASE}\\nmafc_calib_store\\{MODE}"
OUT_ROWS = f"{BASE}\\rows_neuromorphic-k2.6-{MODE}.json"
BRAIN = "azure_v1/Kimi-K2.6"
JUDGE = "openrouter/deepseek-chat-v3.1"


async def main() -> None:
    qa = json.load(open(SRC_ROWS, encoding="utf-8"))["rows"]
    print(f"[{MODE}] {len(qa)} questions, brain {BRAIN}, judge {JUDGE}")

    shutil.rmtree(STORE_COPY, ignore_errors=True)
    shutil.copytree(STORE_SRC, STORE_COPY)
    print(f"[{MODE}] fresh store copy ready")

    llm = RetryingLLMProvider(create_llm_provider(BRAIN), RateLimiter())
    arm = NeuromorphicArm(
        llm_provider=llm,
        embedding_provider=create_embedding_provider("fastembed/BAAI/bge-small-en-v1.5"),
        storage_dir=STORE_COPY,
    )

    rows = []
    t0 = time.perf_counter()
    empties = 0
    for i, r in enumerate(qa):
        if i and i % 10 == 0:
            mins = (time.perf_counter() - t0) / 60
            print(f"    [{MODE}] answered {i}/{len(qa)}, {mins:.1f} min", flush=True)
        answer = ""
        try:
            for attempt in range(3):
                resp = await arm.answer_question(r["question"])
                answer = resp.answer
                if answer.strip():
                    break
                print(f"    [{MODE}] Q{i} blank (attempt {attempt + 1}/3)", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad question ≠ dead run
            print(f"    [{MODE}] ERROR Q{i}: {type(exc).__name__}: {exc}", flush=True)
        if not answer.strip():
            empties += 1
        rows.append({
            "question": r["question"],
            "gold_answer": r["gold_answer"],
            "predicted": answer.strip(),
            "category": r["category"],
            "f1": compute_f1(answer.strip(), r["gold_answer"]),
            "judge_correct": None,
        })

    print(f"[{MODE}] answered all {len(rows)} in "
          f"{(time.perf_counter() - t0) / 60:.1f} min; empties: {empties}")

    judge_llm = create_llm_provider(JUDGE)
    verdicts = await judge_batch(
        items=[{"question": r["question"], "predicted": r["predicted"],
                "gold_answer": r["gold_answer"]} for r in rows],
        judge_provider=judge_llm, concurrency=8,
        on_progress=lambda d, t: print(f"    [{MODE}] judged {d}/{t}"))
    for r, v in zip(rows, verdicts):
        r["judge_correct"] = v.correct if v is not None else None

    judged = [r for r in rows if r.get("judge_correct") is not None]
    acc = sum(1 for r in judged if r["judge_correct"]) / len(judged)
    f1 = sum(r["f1"] for r in rows) / len(rows)
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    print(f"\n[{MODE}] FINAL: judge {acc:.4f} "
          f"({sum(1 for r in judged if r['judge_correct'])}/{len(judged)}), "
          f"f1 {f1:.4f}")
    for c, rs in sorted(by_cat.items()):
        cacc = sum(1 for r in rs if r.get("judge_correct")) / len(rs)
        cf1 = sum(r["f1"] for r in rs) / len(rs)
        print(f"[{MODE}]   {c:<12} {sum(1 for r in rs if r.get('judge_correct')):>3}/{len(rs):<3} "
              f"acc {cacc:.3f}  f1 {cf1:.3f}")

    json.dump({"rows": rows}, open(OUT_ROWS, "w", encoding="utf-8"), indent=2)
    print(f"[{MODE}] written: {OUT_ROWS}")


asyncio.run(main())
