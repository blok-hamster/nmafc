"""mem0 write-gate pilot: does redundant-write-and-merge generalise?

The NMAFC write gate won its pilot (+0.027 F1 overall, +0.103 temporal, at
the price of 2x extraction calls). This pilot asks whether the law holds on
a different memory framework: wrap mem0's single extraction call with the
same vote-and-merge, run conversation 1 of LoCoMo, compare F1 against the
gate-off arm. Same judge family, same fastembed embedder, same answer
prompt as the parity arm.

The seam: mem0's OpenAILLM.generate_response() calls
self.client.chat.completions.create(**params) - exactly the attribute the
arm already monkey-patches to disable thinking. Extraction calls are
identified by params["response_format"] == {"type": "json_object"};
without tools, mem0's _parse_response returns choices[0].message.content,
so a fake response object with that shape is all the merge needs to feed
mem0 one merged JSON blob. Everything downstream (hash dedup, embed,
persist) stays mem0's own code.

Cascade and merge rules, mirroring the NMAFC write gate:
  * fire k-1 samples; buy the kth vote only when the fact sets conflict
  * merge = strict majority over the samples that produced ANY facts;
    ties keep the longest phrasing (the most complete)
  * never store less than baseline on an inconclusive vote: if fewer than
    two samples produced facts, the union survives; if majority pruning
    would leave nothing while the union had something, the union survives.
    mem0 keeps everything it extracts - the gate must never do worse on a
    flaky turn.

Provenance is written to the run log (per-exchange vote counts), never
inside stored fact text - the exact mistake the NMAFC gate just fixed.

Usage (from the nmafc repo root):
  python -I -m scripts.benchmarks._mem0_gate_pilot --arm off
  python -I -m scripts.benchmarks._mem0_gate_pilot --arm on
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, ".")

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

os.environ.setdefault("MEM0_TELEMETRY", "False")

from nmafc.integration.factory import create_llm_provider
from scripts.benchmarks.arms.mem0_local import Mem0Arm
from scripts.benchmarks.datasets.locomo_loader import load_locomo
from scripts.benchmarks.evaluation.f1_score import compute_f1

CONV_INDEX = 0
MAX_QUESTIONS = 50
STORE_ROOT = Path("scripts/benchmarks/results/mem0_gate_pilot")

ANSWER_MODEL = "azure_v1/DeepSeek-V4-Pro"   # same answer brain as the parity arm
EXTRACTION_MODEL = "deepseek/deepseek-chat-v3.1"  # same extraction as parity arm


class _GateStats:
    def __init__(self) -> None:
        self.exchanges = 0
        self.extraction_calls = 0
        self.cascade_votes_bought = 0
        self.facts_seen = 0       # union size per exchange, summed
        self.facts_stored = 0

    def report(self) -> dict:
        return {
            "exchanges": self.exchanges,
            "extraction_calls": self.extraction_calls,
            "calls_per_exchange": round(
                self.extraction_calls / max(self.exchanges, 1), 2),
            "cascade_votes_bought": self.cascade_votes_bought,
            "facts_seen_union_total": self.facts_seen,
            "facts_stored_total": self.facts_stored,
        }


stats = _GateStats()


def _norm(fact: str) -> str:
    return " ".join(fact.lower().split())


def _parse_facts(response_text: str) -> list[str]:
    """Fact texts one extraction sample produced (mem0's JSON shape)."""
    from mem0.memory.utils import extract_json, remove_code_blocks
    try:
        cleaned = remove_code_blocks(response_text or "")
        if not cleaned.strip():
            return []
        payload = json.loads(extract_json(cleaned), strict=False)
        if not isinstance(payload, dict):
            return []
        return [str(m.get("text", "")).strip()
                for m in payload.get("memory", [])
                if isinstance(m, dict) and m.get("text", "").strip()]
    except Exception:
        return []   # a failed parse is a missing vote, like a failed call


def _has_conflict(sample_lists: list[list[str]]) -> bool:
    """True when the fact sets of the non-empty samples disagree."""
    voters = [s for s in sample_lists if s]
    if len(voters) < 2:
        return False
    first = {_norm(f) for f in voters[0]}
    return any({_norm(f) for f in s} != first for s in voters[1:])


def _merge_fact_lists(sample_lists: list[list[str]]) -> list[str]:
    """Deterministic majority merge across extraction samples."""
    voters = [s for s in sample_lists if s]
    if not voters:
        return []
    if len(voters) == 1:
        return list(voters[0])    # lone witness: keep everything it saw

    groups: dict[str, list[str]] = {}
    for s in voters:
        for f in s:
            groups.setdefault(_norm(f), []).append(f)

    nvoters = len(voters)
    out = []
    for _key, variants in groups.items():
        if len(variants) * 2 > nvoters:           # strict majority
            out.append(max(variants, key=len))    # longest phrasing wins
    if not out:
        # Majority wiped everything while the union had facts: an
        # inconclusive vote must not store less than baseline.
        return list(dict.fromkeys(f for s in voters for f in s))
    return out


class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content
        self.tool_calls = None


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self.choices = [_FakeChoice(content)]


def _install_gate(memory_obj, k: int) -> None:
    """Replace mem0's extraction call with vote-and-merge (cascade on)."""
    inner_create = memory_obj.llm.client.chat.completions.create

    def gated_create(*args, **kwargs):
        # Only mem0's additive extraction passes JSON mode through this
        # client; the answer brain calls go through the nmafc provider.
        if kwargs.get("response_format") != {"type": "json_object"}:
            return inner_create(*args, **kwargs)

        # kwargs (including response_format) pass through UNTOUCHED: the
        # sample calls need JSON mode as much as the original call did.
        samples: list[list[str]] = []
        # k-1 votes first; each is one extraction call.
        for _ in range(k - 1):
            try:
                r = inner_create(*args, **kwargs)
                samples.append(_parse_facts(
                    r.choices[0].message.content or ""))
            except Exception:
                samples.append([])        # failed call = missing vote
        stats.exchanges += 1
        stats.extraction_calls += k - 1

        if _has_conflict(samples):
            stats.cascade_votes_bought += 1
            stats.extraction_calls += 1
            try:
                r = inner_create(*args, **kwargs)
                samples.append(_parse_facts(
                    r.choices[0].message.content or ""))
            except Exception:
                samples.append([])

        merged = _merge_fact_lists(samples)
        stats.facts_seen += len({v for s in samples for v in s})
        stats.facts_stored += len(merged)

        payload = json.dumps({"memory": [
            {"id": str(i), "memory": t, "text": t, "event": "ADD"}
            for i, t in enumerate(merged)]})
        return _FakeResponse(payload)

    memory_obj.llm.client.chat.completions.create = gated_create


async def run_arm(tag: str, gate_on: bool, k: int) -> None:
    conversations = load_locomo()
    conv = conversations[CONV_INDEX]

    llm = create_llm_provider(ANSWER_MODEL)
    store_dir = STORE_ROOT / f"gate_{tag}"
    arm = Mem0Arm(model_id=EXTRACTION_MODEL, llm_provider=llm,
                  store_dir=str(store_dir))
    if gate_on:
        _install_gate(arm._memory, k)

    print(f"[mem0 gate pilot] arm={tag} conv={conv.sample_id} k={k} "
          f"gate={'ON' if gate_on else 'OFF'}", flush=True)

    t0 = time.time()
    await arm.ingest_conversation(conv.get_flat_history())
    ingest_min = (time.time() - t0) / 60
    print(f"ingest done in {ingest_min:.1f} min | {stats.report()}", flush=True)

    qa_pairs = conv.qa_pairs[:MAX_QUESTIONS]
    rows = []
    for qa in qa_pairs:
        resp = await arm.answer_question(qa.question)
        f1 = compute_f1(resp.answer, qa.answer)
        rows.append({"category": qa.category,
                     "category_name": qa.category_name,
                     "question": qa.question, "gold": qa.answer,
                     "answer": resp.answer, "f1": round(f1, 4)})

    mean_f1 = sum(r["f1"] for r in rows) / max(len(rows), 1)
    print(f"answered {len(rows)} questions, mean F1 = {mean_f1:.3f}",
          flush=True)

    out = STORE_ROOT / f"results_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "arm": tag, "gate_on": gate_on, "k": k,
        "conversation": conv.sample_id,
        "ingest_minutes": round(ingest_min, 1),
        "stats": stats.report(),
        "mean_f1": round(mean_f1, 4),
        "rows": rows}, indent=1), encoding="utf-8")
    print("wrote", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["off", "on"], required=True)
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()
    asyncio.run(run_arm(args.arm, args.arm == "on", args.k))


if __name__ == "__main__":
    main()
