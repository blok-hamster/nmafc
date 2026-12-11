"""Re-judge stored benchmark predictions with GPT-4o-mini.

Why: the Kimi-brain runs were judged by Kimi-K2.6 (same model as the answer
model). Internally fair - every arm got the same judge - but published
LoCoMo numbers use GPT-4o-mini/GPT-4.1 judges, so a cross-judge re-scoring
of the SAME predictions makes our numbers directly comparable to the
published ones without re-running any system.

Method: the exact judge prompt from evaluation/llm_judge.py (Zep/LongMemEval
protocol), sent to openai/gpt-4o-mini via OpenRouter, one call per question.
Writes NEW rows files (never overwrites the originals): rows_<stem>_gpt4omini.json
with the original fields plus judge_model="openai/gpt-4o-mini" and the new
verdict in judge_correct_mini (original judge_correct preserved).

  python scripts/benchmarks/rejudge_gpt4omini.py
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "vs_backboard")

# identical to evaluation/llm_judge.py - do not edit one without the other
JUDGE_SYSTEM_PROMPT = """You are an expert evaluator for a conversational memory benchmark.
Your job is to determine whether a predicted answer correctly addresses the question
given a gold (reference) answer.

Rules:
- The predicted answer does NOT need to be word-for-word identical to the gold answer.
- It IS correct if it conveys the same factual information, even if phrased differently.
- It IS correct if it contains the gold answer as part of a longer response.
- It is INCORRECT if it contradicts the gold answer, provides wrong information,
  says "I don't know" when an answer exists, or answers a different question.
- For temporal questions: dates/times must match (approximate is OK if within reason).
- For adversarial questions: correctly identifying unanswerable questions counts as correct.

Respond with ONLY a JSON object:
{"correct": true/false, "confidence": 0.0-1.0, "reasoning": "brief explanation"}"""

JUDGE_USER_TEMPLATE = """Question: {question}

Gold Answer: {gold_answer}

Predicted Answer: {predicted_answer}

Is the predicted answer correct? Respond with JSON only."""

JUDGE_MODEL = "openai/gpt-4o-mini"

ARMS = [
    "rows_neuromorphic-kimi-k2.6-rescued.json",
    "rows_mem0-Kimi-K2.6.json",
    "rows_backboard-kimi-k2.6-rescued.json",
    "rows_neuromorphic-deepseek-chat-v3.1-rescued.json",
    "rows_mem0-deepseek-chat-v3.1-rescued.json",
    "rows_backboard-deepseek-chat-v3.1-old.json",
    "rows_neuromorphic-k2.6-control.json",
    "rows_neuromorphic-k2.6-calib.json",
]


def load_key():
    # .env files only - never echo the value. An OPENROUTER_SECRETS env var
    # may name an additional .env file; no hardcoded personal paths.
    candidates = [os.path.join(os.path.dirname(HERE), "..", ".env"),
                  os.path.join(HERE, "..", "..", ".env")]
    extra = os.environ.get("OPENROUTER_SECRETS")
    if extra:
        candidates.append(extra)
    for path in candidates:
        p = os.path.normpath(path)
        if os.path.exists(p):
            for line in io.open(p, encoding="utf-8", errors="replace"):
                for k in ("OPENROUTER_API_KEY=", "OPENROUTER_KEY="):
                    if line.startswith(k):
                        return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("OPENROUTER_API_KEY", "")


def judge_once(key, item):
    body = json.dumps({
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": JUDGE_USER_TEMPLATE.format(
                question=item["question"],
                gold_answer=item["gold_answer"],
                predicted_answer=item["predicted"])},
        ],
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    last = None
    for attempt in range(4):
        try:
            d = json.load(urllib.request.urlopen(req, timeout=120))
            text = d["choices"][0]["message"]["content"] or ""
            return _parse(text)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(3 * (attempt + 1))
                last = "429"
                continue
            return False, 0.0, f"HTTP {e.code}"
        except Exception as e:
            last = str(e)[:60]
            time.sleep(2)
    return False, 0.0, f"failed after retries: {last}"


def _parse(response):
    """Same semantics as llm_judge._parse_judge_response."""
    response = (response or "").strip()
    if response.startswith("```"):
        response = "\n".join(line for line in response.split("\n")
                             if not line.startswith("```"))
    try:
        data = json.loads(response)
        return bool(data.get("correct", False)), float(data.get("confidence", 0.5)), ""
    except (json.JSONDecodeError, ValueError):
        lower = response.lower()
        return ("true" in lower and "false" not in lower), 0.3, "fallback-parse"


def main():
    key = load_key()
    if not key:
        sys.exit("no OPENROUTER key found in .env / secrets.env")
    print(f"judge: {JUDGE_MODEL}, arms: {len(ARMS)}")

    for fname in ARMS:
        src = os.path.join(RESULTS, fname)
        if not os.path.exists(src):
            print(f"skip {fname} (missing)")
            continue
        rows = json.load(open(src, encoding="utf-8"))
        if isinstance(rows, dict):
            rows = rows.get("rows") or rows.get("results")
        out_name = fname.replace(".json", "_gpt4omini.json")
        dst = os.path.join(RESULTS, out_name)
        if os.path.exists(dst):
            print(f"skip {out_name} (already done)")
            continue
        t0 = time.time()
        n_ok = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(judge_once, key, r): i for i, r in enumerate(rows)}
            while futs:
                done, _ = wait(futs, return_when=FIRST_COMPLETED)
                for fut in done:
                    i = futs.pop(fut)
                    correct, conf, note = fut.result()
                    rows[i]["judge_correct_mini"] = correct
                    rows[i]["judge_confidence_mini"] = conf
                    if note:
                        rows[i]["judge_note"] = note
                    n_ok += 1
                if n_ok % 50 < len(done):
                    print(f"  {fname}: {n_ok}/{len(rows)} "
                          f"({time.time()-t0:.0f}s)", flush=True)
        corr = sum(1 for r in rows if r.get("judge_correct_mini"))
        json.dump(rows, open(dst, "w", encoding="utf-8"), ensure_ascii=False,
                  indent=1)
        print(f"{fname[:-5]:<48} mini-judge: {corr}/{len(rows)} "
              f"({corr/len(rows)*100:.1f}%)  [{time.time()-t0:.0f}s] "
              f"-> {out_name}", flush=True)

    # summary table over everything re-judged
    print("\n=== GPT-4o-mini judge, all arms ===")
    for fname in ARMS:
        dst = os.path.join(RESULTS, fname.replace(".json", "_gpt4omini.json"))
        if not os.path.exists(dst):
            continue
        rows = json.load(open(dst, encoding="utf-8"))
        n = len(rows)
        corr = sum(1 for r in rows if r.get("judge_correct_mini"))
        na = [r for r in rows if r["category"] != "adversarial"]
        corr_na = sum(1 for r in na if r.get("judge_correct_mini"))
        print(f"{fname[:-15]:<48} {corr:>3}/{n} ({corr/n*100:4.1f}%)   "
              f"no-adv: {corr_na}/{len(na)} ({corr_na/len(na)*100:4.1f}%)")


if __name__ == "__main__":
    main()
