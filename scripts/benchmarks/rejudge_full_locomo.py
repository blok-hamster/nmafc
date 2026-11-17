"""Re-judge the EXISTING full-LoCoMo (1,986 question) predictions with GPT-4o-mini.

The Aug 19 full-benchmark runs (results/full_v2, results/locomo_full) stored
every predicted answer. Re-judging them with the published-standard judge
(GPT-4o-mini, same Zep/LongMemEval prompt as llm_judge.py) costs cents and
needs no re-run. Writes <checkpoint>_gpt4omini.json files next to the
originals - originals are never modified.

  python scripts/benchmarks/rejudge_full_locomo.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rejudge_gpt4omini import JUDGE_SYSTEM_PROMPT, JUDGE_USER_TEMPLATE, \
    JUDGE_MODEL, load_key, judge_once  # noqa: E402

TARGETS = [
    "results/full_v2/results.json:neuromorphic",
    "results/full_v2/results.json:neuromorphic_tuned",
    "results/locomo_full/results.json:neuromorphic",
    "results/locomo_full/results.json:neuromorphic_tuned",
    "results/locomo_full/results.json:rag",
    "results/locomo_full/results.json:raw_llm",
]


def main():
    key = load_key()
    if not key:
        sys.exit("no OPENROUTER key found")
    print(f"judge: {JUDGE_MODEL}")

    for spec in TARGETS:
        rel, arm = spec.split(":")
        src = os.path.join(HERE, rel)
        dst = src.replace(".json", f"_gpt4omini_{arm}.json")
        if os.path.exists(dst):
            print(f"skip {dst} (done)")
            continue
        blob = json.load(open(src, encoding="utf-8"))
        rows = blob["results"][arm]["question_results"]
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(judge_once, key, r): i
                    for i, r in enumerate(rows)}
            n = 0
            while futs:
                done, _ = wait(futs, return_when=FIRST_COMPLETED)
                for fut in done:
                    i = futs.pop(fut)
                    correct, conf, note = fut.result()
                    rows[i]["judge_correct_mini"] = correct
                    rows[i]["judge_confidence_mini"] = conf
                    n += 1
                    if n % 200 == 0:
                        print(f"  {arm}: {n}/{len(rows)} "
                              f"({time.time()-t0:.0f}s)", flush=True)
        corr = sum(1 for r in rows if r.get("judge_correct_mini"))
        na = [r for r in rows if r.get("category") != "adversarial"]
        corr_na = sum(1 for r in na if r.get("judge_correct_mini"))
        out = {"arm": arm, "source": rel, "n": len(rows),
               "judge_model": JUDGE_MODEL,
               "correct": corr, "accuracy": corr / len(rows),
               "no_adv_n": len(na), "no_adv_correct": corr_na,
               "no_adv_accuracy": corr_na / len(na) if na else 0,
               "question_results": rows}
        json.dump(out, open(dst, "w", encoding="utf-8"), indent=1)
        print(f"{arm:<22} {corr}/{len(rows)} ({corr/len(rows)*100:.1f}%)   "
              f"no-adv: {corr_na}/{len(na)} ({corr_na/len(na)*100:.1f}%)  "
              f"[{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
