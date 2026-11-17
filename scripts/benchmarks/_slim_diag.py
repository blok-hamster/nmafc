"""Diagnose the slim regression: per-category, overlap with original, samples."""
import json
import sys
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = r"C:\nmafc_vs_backboard\nmafc\scripts\benchmarks\results\vs_backboard"

orig = json.load(open(f"{BASE}\\rows_neuromorphic-deepseek-chat-v3.1.json",
                      encoding="utf-8"))
slim = json.load(open(f"{BASE}\\rows_neuromorphic-slim-deepseek-chat-v3.1.json",
                      encoding="utf-8"))

for label, data in (("original", orig), ("slim", slim)):
    by_cat = defaultdict(lambda: [0, 0, 0.0])  # n, judge, f1
    ctxs = []
    errs = 0
    for r in data["rows"]:
        c = r.get("category", "?")
        by_cat[c][0] += 1
        by_cat[c][2] += r["f1"]
        if r.get("judge_correct") is not None:
            by_cat[c][1] += bool(r["judge_correct"])
        if r.get("error"):
            errs += 1
        if "context_tokens" in r:
            ctxs.append(r["context_tokens"])
    print(f"== {label} == errors: {errs}")
    for c, (n, j, f1) in sorted(by_cat.items()):
        print(f"  {c:<14} judge {j:>3}/{n:<4} f1 {f1 / n:.3f}")
    ctxs.sort()
    print(f"  ctx tokens: min {ctxs[0]}, med {ctxs[len(ctxs)//2]}, max {ctxs[-1]}")
    empty = sum(1 for r in data["rows"] if not (r.get("predicted") or "").strip())
    print(f"  empty answers: {empty}")

# how do slim vs original diverge on the SAME questions
o_map = {r["question"]: r for r in orig["rows"]}
gained, lost = [], []
for r in slim["rows"]:
    o = o_map.get(r["question"])
    if not o or r.get("judge_correct") is None or o.get("judge_correct") is None:
        continue
    if r["judge_correct"] and not o["judge_correct"]:
        gained.append(r)
    if o["judge_correct"] and not r["judge_correct"]:
        lost.append(r)
print(f"\nslim gained {len(gained)}, lost {len(lost)} vs original")
print("\n--- sample LOST (original right, slim wrong) ---")
for r in lost[:5]:
    print(f"Q: {r['question'][:80]}")
    print(f"  gold: {r['gold_answer'][:60]} | slim: {r['predicted'][:60]} "
          f"| orig: {o_map[r['question']]['predicted'][:60]} | ctx {r.get('context_tokens')}")
