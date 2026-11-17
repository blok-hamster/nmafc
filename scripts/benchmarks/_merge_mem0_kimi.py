"""Merge the mem0-Kimi-K2.6 answer splinters into one rows file and report
blank answers (candidates for rescue against the intact store).

Each splinter file is {"summary": ..., "rows": [...]} with rows in question
order covering its [offset, end) range; concatenating the parts in offset
order rebuilds the full 0-198 sequence.
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).parent / "results" / "vs_backboard"
PARTS = [
    "rows_mem0-Kimi-K2.6.json",       # q0 from the ingest smoke run
    "rows_mem0-Kimi-K2.6_o1.json",    # q1-64
    "rows_mem0-Kimi-K2.6_o65.json",   # q65-129
    "rows_mem0-Kimi-K2.6_o130.json",  # q130-198
]

merged: list[dict] = []
for name in PARTS:
    data = json.loads((RESULTS / name).read_text(encoding="utf-8"))
    merged.extend(data["rows"])

blanks = [i for i, r in enumerate(merged)
          if not (r.get("predicted") or "").strip()]
missing_judge = [i for i, r in enumerate(merged)
                 if r.get("judge_correct") is None]

(RESULTS / "rows_mem0-Kimi-K2.6.json").write_text(
    json.dumps({"rows": merged}, indent=2), encoding="utf-8")

print(f"merged rows: {len(merged)}")
print(f"blank answers: {len(blanks)} {blanks}")
print(f"rows missing a judge verdict: {len(missing_judge)} {missing_judge}")
f1 = sum(r.get("f1", 0.0) for r in merged) / len(merged)
jacc = sum(1 for r in merged if r.get("judge_correct")) / len(merged)
print(f"quick F1: {f1:.4f}   judge-acc: {jacc:.4f}")
