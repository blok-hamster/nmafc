import os
import sqlite3
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
db = os.path.join(os.environ["TEMP"], "nmafc_bench_neuro_hclcbwll", "cold.db")
c = sqlite3.connect(db)
tabs = [r[0] for r in c.execute("select name from sqlite_master where type='table'")]
print("tables:", tabs)
for t in tabs:
    n = c.execute(f"select count(*) from {t}").fetchone()[0]
    cols = [d[1] for d in c.execute(f"pragma table_info({t})")]
    print(f"{t}: {n} rows, cols={cols}")
    if "turn" in cols:
        print(f"   max turn: {c.execute(f'select max(turn) from {t}').fetchone()[0]}")
