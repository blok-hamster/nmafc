"""Assemble the final honest comparison table from the rows files.

summary.json is last-writer-wins across parallel processes, so the table is
built directly from the per-arm rows files. Each entry names its rows file,
brain, judge, and any rescue/caveat. Per-category judge accuracy and F1,
plus overall score, context size, and empty-count.
"""
import collections
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = r"C:\nmafc_vs_backboard\nmafc\scripts\benchmarks\results\vs_backboard"

# (label, rows file, brain host note)
ARMS = [
    ("nmafc  ds", "rows_neuromorphic-deepseek-chat-v3.1-rescued.json",
     "openrouter ds-v3.1 / judge kimi"),
    ("mem0   ds", "rows_mem0-deepseek-chat-v3.1-rescued.json",
     "openrouter ds-v3.1 / judge kimi"),
    ("backbd ds", "rows_backboard-deepseek-chat-v3.1-old.json",
     "openrouter ds-v3.1 / judge kimi — NOT rescued, understated"),
    ("nmafc  kimi", "rows_neuromorphic-kimi-k2.6-rescued.json",
     "openrouter kimi / judge deepseek (cross re-judged)"),
    ("backbd kimi", "rows_backboard-kimi-k2.6-rescued.json",
     "openrouter kimi, answers rescued on azure / judge deepseek"),
    ("mem0   kimi", "rows_mem0-Kimi-K2.6.json",
     "AZURE kimi / judge deepseek"),
]


def main() -> None:
    cats = ["single-hop", "multi-hop", "temporal", "open-domain", "adversarial"]
    loaded = {}
    for label, fn, note in ARMS:
        try:
            data = json.load(open(f"{BASE}\\{fn}", encoding="utf-8"))
        except FileNotFoundError:
            print(f"-- {label}: {fn} missing, skipped")
            continue
        loaded[label] = (data["rows"], note)

    hdr = f"{'arm':<13}{'judge':>9}{'F1':>7}{'ctx/Q':>7}{'empty':>7}  " \
          + "".join(f"{c[:9]:>10}" for c in cats)
    print(hdr)
    print("-" * len(hdr))
    for label, (rows, note) in loaded.items():
        judged = [r for r in rows if r.get("judge_correct") is not None]
        corr = sum(1 for r in judged if r["judge_correct"])
        f1 = sum(r["f1"] for r in rows) / len(rows)
        ctx = [r["context_tokens"] for r in rows if r.get("context_tokens")]
        empty = sum(1 for r in rows if not (r.get("predicted") or "").strip()
                    and not r.get("error"))
        by_cat = collections.defaultdict(list)
        for r in rows:
            by_cat[r["category"]].append(r)
        cells = ""
        for c in cats:
            v = by_cat.get(c, [])
            j = [r for r in v if r.get("judge_correct") is not None]
            jc = sum(1 for r in j if r["judge_correct"])
            cells += f"{jc:>3}/{len(j):<3}{sum(r['f1'] for r in v)/max(1,len(v)):>4.2f}"
        print(f"{label:<13}{corr:>4}/{len(judged)} ({corr/max(1,len(judged)):.0%})"
              f"{f1:>7.3f}{sum(ctx)//max(1,len(ctx)):>7}{empty:>7}  {cells}")
        print(f"{'':<13}{note}")


main()
