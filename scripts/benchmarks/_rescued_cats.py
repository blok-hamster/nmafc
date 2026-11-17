import collections
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
d = json.load(open(r"scripts\benchmarks\results\vs_backboard"
                   r"\rows_neuromorphic-deepseek-chat-v3.1-rescued.json",
                   encoding="utf-8"))
b = collections.defaultdict(lambda: [0, 0, 0.0])
for r in d["rows"]:
    if r.get("judge_correct") is None:
        continue
    e = b[r["category"]]
    e[0] += 1
    e[1] += 1 if r["judge_correct"] else 0
    e[2] += r["f1"]
for c, v in sorted(b.items()):
    print(f"{c:<14} judge {v[1]}/{v[0]} f1 {v[2] / v[0]:.3f}")
