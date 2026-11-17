import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = r"C:\nmafc_vs_backboard\nmafc\scripts\benchmarks\results\vs_backboard"
d = json.load(open(f"{BASE}\\rows_mem0-kimi-k2.6_o150.json", encoding="utf-8"))
rows = d["rows"]
empty = sum(1 for r in rows if not (r.get("predicted") or "").strip())
print(f"n={len(rows)} empty={empty} errors={sum(1 for r in rows if r.get('error'))}")
for r in rows[:8]:
    print(f"Q: {r['question'][:60]}")
    print(f"  gold: {r['gold_answer'][:45]!r}  pred: {r['predicted'][:60]!r} "
          f"j={r.get('judge_correct')} f1={r['f1']:.2f}")
