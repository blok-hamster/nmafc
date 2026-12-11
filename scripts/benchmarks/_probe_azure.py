"""One chat + one embedding call against the Azure route, to see if it's alive."""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from dotenv import load_dotenv

load_dotenv(r"C:\nmafc_vs_backboard\nmafc\.env")

import urllib.request


def call(path, body, kind):
    url = f"{os.environ['AZURE_OPENAI_ENDPOINT']}{path}"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['AZURE_OPENAI_API_KEY']}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.load(r)
        if kind == "chat":
            print("chat OK:", data["choices"][0]["message"]["content"][:80])
        else:
            print("embed OK, dims:", len(data["data"][0]["embedding"]))
    except Exception as e:
        print(f"{kind} FAIL: {e}")
        try:
            print("   body:", e.read().decode()[:300])
        except Exception:
            pass


import json

call("/chat/completions",
     {"model": "DeepSeek-V4-Pro",
      "messages": [{"role": "user", "content": "Say OK."}]}, "chat")
call("/embeddings",
     {"model": "text-embedding-3-small", "input": "hello"}, "embed")
