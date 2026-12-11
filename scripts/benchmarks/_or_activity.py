"""OpenRouter per-model spend breakdown, read from .env (key never printed)."""
import json
import os
import sys
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv

load_dotenv(r"C:\nmafc_vs_backboard\nmafc\.env")

import urllib.request

key = os.environ["OPENROUTER_API_KEY"]
hdrs = {"Authorization": f"Bearer {key}", "User-Agent": "nmafc-bench/1.0"}

# total key usage first (always available)
req = urllib.request.Request("https://openrouter.ai/api/v1/auth/key", headers=hdrs)
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        keyinfo = json.load(r)["data"]
    print(f"key total usage: ${keyinfo.get('usage', 0):.4f}"
          f"  limit: {keyinfo.get('limit')}  free_tier: {keyinfo.get('is_free_tier')}")
except Exception as e:
    print(f"auth/key failed: {e}")

req = urllib.request.Request("https://openrouter.ai/api/v1/activity", headers=hdrs)
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
except Exception as e:
    print(f"activity endpoint unavailable: {e}")
    sys.exit(0)

items = data.get("data", [])
by_model = defaultdict(lambda: {"spend": 0.0, "prompt": 0, "completion": 0, "reasoning": 0, "n": 0})
for it in items:
    m = it.get("model_short", "?")
    u = it.get("usage", 0.0) or 0.0
    b = by_model[m]
    b["spend"] += u
    b["prompt"] += it.get("prompt_tokens", 0) or 0
    b["completion"] += it.get("completion_tokens", 0) or 0
    b["reasoning"] += it.get("reasoning_tokens", 0) or 0
    b["n"] += 1

print(f"activity window total: ${sum(b['spend'] for b in by_model.values()):.4f}")
print(f"{'model':<34} {'spend $':>9} {'reqs':>6} {'prompt':>12} {'compl':>12} {'reasoning':>11}")
for m, b in sorted(by_model.items(), key=lambda kv: -kv[1]["spend"]):
    print(f"{m:<34} {b['spend']:>9.4f} {b['n']:>6} {b['prompt']:>12,} "
          f"{b['completion']:>12,} {b['reasoning']:>11,}")
