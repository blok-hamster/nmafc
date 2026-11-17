"""Per-category breakdown across the finished deepseek arms, focused on temporal."""
import json
import sys
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = r"C:\nmafc_vs_backboard\nmafc\scripts\benchmarks\results\vs_backboard"

arms = {
    "backboard-ds": "rows_backboard-deepseek-chat-v3.1.json",
    "mem0-ds": "rows_mem0-deepseek-chat-v3.1.json",
    "nmafc-ds": "rows_neuromorphic-deepseek-chat-v3.1.json",
}

cats = defaultdict(lambda: defaultdict(lambda: {"f1": 0.0, "n": 0, "judge": 0, "jn": 0}))
for label, fname in arms.items():
    data = json.load(open(f"{BASE}\\{fname}", encoding="utf-8"))
    for r in data["rows"]:
        c = r.get("category", "?")
        cats[c][label]["f1"] += r["f1"]
        cats[c][label]["n"] += 1
        if r.get("judge_correct") is not None:
            cats[c][label]["jn"] += 1
            if r["judge_correct"]:
                cats[c][label]["judge"] += 1

print(f"{'category':<22} {'arm':<14} {'n':>4} {'F1':>7} {'judge':>7}")
print("-" * 60)
for c in sorted(cats):
    for label in arms:
        b = cats[c][label]
        f1 = b["f1"] / b["n"] if b["n"] else 0
        j = f"{b['judge']}/{b['jn']}" if b["jn"] else "—"
        print(f"{c:<22} {label:<14} {b['n']:>4} {f1:>7.3f} {j:>7}")
    print()

# temporal questions: which does each arm get right, and overlap
print("TEMPORAL question-level check (judge-correct sets):")
tsets = {}
for label, fname in arms.items():
    data = json.load(open(f"{BASE}\\{fname}", encoding="utf-8"))
    qs = [r["question"] for r in data["rows"]
          if r.get("category") == "temporal" and r.get("judge_correct")]
    tsets[label] = set(qs)
    print(f"  {label}: {len(qs)} temporal judge-correct")
labels = list(tsets)
print(f"  all three right: {len(tsets[labels[0]] & tsets[labels[1]] & tsets[labels[2]])}")
for i in labels:
    others = [o for o in labels if o != i]
    union_others = set().union(*(tsets[o] for o in others))
    print(f"  only {i} right: {len(tsets[i] - union_others)}")
    print(f"  {i} misses that others got: "
          f"{len(union_others - tsets[i])}")
