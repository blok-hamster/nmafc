"""NMAFC vs backboard.io — same 200 turns, same questions, whose memory wins.

Protocol
--------
One LoCoMo conversation is truncated to its first --turns turns (default 200).
Every arm ingests EXACTLY that truncated history and then answers the
conversation's full QA set, so the two memory systems are compared on
identical evidence with an identical brain:

  * backboard-<model>  — hosted memory, POSTed one message per exchange,
    memory_pro="Auto" while ingesting and "Readonly" while answering.
  * neuromorphic       — NMAFC run locally, LLM via openrouter (same model id),
    embeddings/judge from the .env defaults the dev benchmark uses.
  * raw                — optional no-memory baseline (full history stuffed in
    context), included with --arms raw.

The same model answers on both sides; only the memory differs. Answers are
scored two ways, exactly as run_locomo does: token-overlap F1 and an
independent LLM judge. Costs are recorded per arm: tokens for both, plus
backboard's billed memory operations (its Ops count x price is the number to
compare against NMAFC's token bill).

Usage:
    python -m scripts.benchmarks.run_vs_backboard --smoke
    python -m scripts.benchmarks.run_vs_backboard --turns 200 --conversations 1
    python -m scripts.benchmarks.run_vs_backboard \
        --models deepseek/deepseek-chat-v3.1,moonshotai/kimi-k2.6
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from nmafc.integration.factory import (
    create_embedding_provider,
    create_llm_provider,
)

from .arms.backboard import BackboardArm
from .arms.graphiti_arm import GraphitiArm
from .arms.mem0_local import Mem0Arm
from .arms.neuromorphic import NeuromorphicArm
from .arms.raw_llm import RawLLMArm
from .datasets.locomo_loader import load_locomo
from .evaluation.f1_score import compute_f1
from .evaluation.llm_judge import judge_batch
from .evaluation.metrics import ArmMetrics
from .resilience import RateLimiter, RetryingLLMProvider

DEFAULT_MODELS = "deepseek/deepseek-chat-v3.1,moonshotai/kimi-k2.6"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NMAFC vs backboard.io, 200 turns")
    p.add_argument("--models", default=DEFAULT_MODELS,
                   help="Comma-separated openrouter model ids")
    p.add_argument("--arms", default="backboard,neuromorphic",
                   help="Comma-separated: backboard,neuromorphic,raw")
    p.add_argument("--turns", type=int, default=200,
                   help="Truncate each conversation to this many turns")
    p.add_argument("--conversations", type=int, default=1)
    p.add_argument("--conversation-id", default=None,
                   help="Pick a specific LoCoMo sample_id instead of the first N")
    p.add_argument("--max-questions", type=int, default=None)
    p.add_argument("--question-offset", type=int, default=0,
                   help="Answer only questions [offset, max_questions) — "
                        "lets several processes split one arm's QA list and "
                        "share one on-disk store (search is read-only)")
    p.add_argument("--skip-ingest", action="store_true",
                   help="Skip ingest entirely — for relaunching an arm whose "
                        "store/thread already holds the ingested history")
    p.add_argument("--output", default="scripts/benchmarks/results/vs_backboard/")
    p.add_argument("--judge", default=None,
                   help="Judge provider string. Default: cross-judging — the "
                        "OTHER model in --models grades each run, so the "
                        "judge is never the model being graded and no extra "
                        "provider is needed")
    p.add_argument("--embedding", default="fastembed/BAAI/bge-small-en-v1.5",
                   help="Embedding provider string, shared by every arm. "
                        "Default is the local fastembed model because the "
                        "azure_v1/text-embedding-3-small route in the dev "
                        ".env is dead (401, stale key)")
    p.add_argument("--provider", default="openrouter",
                   help="LLM host prefix for the answer brain, e.g. "
                        "openrouter or azure_v1 (model ids are host-local)")
    p.add_argument("--judge-provider", default="openrouter",
                   help="LLM host prefix for the judge model")
    p.add_argument("--skip-judge", action="store_true")
    p.add_argument("--smoke", action="store_true",
                   help="10 turns, 3 questions, 1 model — checks the plumbing")
    p.add_argument("--ingest-concurrency", type=int, default=4,
                   help="Parallel backboard ingest POSTs (nmafc ingests "
                        "sequentially by design)")
    return p.parse_args()


def truncate_history(conv, max_turns: int):
    """The first max_turns turns of the flat history, verbatim."""
    history = conv.get_flat_history()
    if max_turns and len(history) > max_turns:
        cut = history[:max_turns]
        print(f"  {conv.sample_id}: truncated {len(history)} -> {len(cut)} turns")
        return cut
    return history


def make_arm(name, model_id, llm_provider, embedding_provider,
             ingest_concurrency: int, output_dir: Path | None = None,
             conv_id: str = "", turns: int = 0):
    if name == "backboard":
        return BackboardArm(model_id=model_id, llm_provider=llm_provider)
    if name == "neuromorphic":
        arm = NeuromorphicArm(llm_provider=llm_provider,
                              embedding_provider=embedding_provider)
        if model_id:
            # model-unique label so parallel per-model processes don't
            # share a checkpoint file
            arm.name = f"neuromorphic-{model_id.split('/')[-1]}"
        return arm
    if name == "neuromorphic-slim":
        # Same store, same retrieval, same answers pipeline — only the
        # RENDERING is trimmed: fewer facts restated, near-copies dropped,
        # hydrated turns cut to their best-matching lines, session headers
        # printed once. The store must be a prepared COPY of a completed
        # run's store (ingest is skipped; the copy absorbs the answer-time
        # reinforcement writes so the original stays untouched).
        store = output_dir / "nmafc_slim_store" / model_id.replace("/", "_")
        slim = {
            "context_facts_top_k": 10,   # render 10 of the 20 ranked facts
            "fact_overlap_max": 0.8,     # drop near-copy facts
            "hydrate_lines": 2,          # 2 best speaker lines per turn
            "hydrate_full_turns": 1,     # top-ranked turn stays whole
            "dedupe_source_headers": True,
        }
        arm = NeuromorphicArm(llm_provider=llm_provider,
                              embedding_provider=embedding_provider,
                              storage_dir=str(store),
                              decay_overrides=slim)
        arm.name = f"neuromorphic-slim-{model_id.split('/')[-1]}"
        return arm
    if name == "mem0":
        # stores are keyed by turn count as well as conversation: a store
        # holds exactly the facts extracted from that truncation, so a
        # 10-turn smoke and a 200-turn real run never share one.
        store = output_dir / "mem0_stores" / model_id.replace("/", "_") / \
            f"t{turns}" / (conv_id or "current")
        arm = Mem0Arm(model_id=model_id, llm_provider=llm_provider,
                      store_dir=str(store))
        if conv_id:
            arm._user_id = conv_id
        return arm
    if name == "graphiti":
        # graphiti's group_id validator allows only alphanumerics, dashes
        # and underscores — fold every other character (dots, slashes).
        gid = "".join(c if c.isalnum() or c in "-_" else "-"
                      for c in f"{model_id}--{conv_id or 'current'}--{turns}")
        return GraphitiArm(model_id=model_id, group_id=gid,
                           llm_provider=llm_provider)
    if name == "raw":
        return RawLLMArm(llm_provider=llm_provider)
    raise SystemExit(f"unknown arm '{name}'")


async def answer_questions(arm, qa_pairs, offset: int = 0,
                           end: int | None = None) -> list[dict]:
    rows = []
    t0 = time.perf_counter()
    answered = 0
    total = (end or len(qa_pairs)) - offset
    for i, qa in enumerate(qa_pairs):
        if i < offset or (end is not None and i >= end):
            continue
        answered += 1
        done = i - offset
        if done and done % 10 == 0:
            mins = (time.perf_counter() - t0) / 60
            eta = mins / (i - offset) * (total - (i - offset)) if i - offset else 0
            print(f"    [{arm.name}] answered {i - offset}/{total}, "
                  f"{mins:.1f} min, ~{eta:.1f} min left", flush=True)
        try:
            resp = await arm.answer_question(qa.question)
        except Exception as e:  # noqa: BLE001 - one bad question ≠ dead run
            print(f"    ERROR Q{i}: {e}", flush=True)
            rows.append({"question": qa.question, "gold_answer": qa.answer,
                         "predicted": "", "category": qa.category_name,
                         "f1": 0.0, "judge_correct": None, "error": str(e)})
            continue
        rows.append({
            "question": qa.question,
            "gold_answer": qa.answer,
            "predicted": resp.answer,
            "category": qa.category_name,
            "f1": compute_f1(resp.answer, qa.answer),
            "judge_correct": None,
            "latency_ms": resp.latency_ms,
            "context_tokens": resp.context_tokens,
        })
    return rows


def summarize(name: str, model_id: str, rows: list[dict],
              metrics: ArmMetrics, extra: dict) -> dict:
    judged = [r for r in rows if r.get("judge_correct") is not None]
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    return {
        "arm": name,
        "model": model_id,
        "n_questions": len(rows),
        "f1_overall": round(sum(r["f1"] for r in rows) / max(1, len(rows)), 4),
        "judge_accuracy": round(
            sum(1 for r in judged if r["judge_correct"]) / len(judged), 4)
            if judged else None,
        "f1_by_category": {c: round(sum(r["f1"] for r in v) / len(v), 4)
                           for c, v in sorted(by_cat.items())},
        "total_tokens": metrics.total_tokens,
        "avg_context_tokens": round(metrics.avg_context_tokens, 1),
        "avg_latency_ms": round(metrics.avg_latency_ms, 0),
        **extra,
    }


async def run_one(arm_name, model_id, conv, history, qa_pairs, args,
                  llm_provider, embedding_provider, judge_provider,
                  output_dir: Path) -> dict:
    arm = make_arm(arm_name, model_id, llm_provider, embedding_provider,
                   args.ingest_concurrency, output_dir, conv.sample_id,
                   args.turns)
    label = f"{arm.name}"
    print(f"\n{'=' * 60}\n  {label} on {conv.sample_id} "
          f"({len(history)} turns, {len(qa_pairs)} questions)\n{'=' * 60}",
          flush=True)

    ckpt = output_dir / (
        f"checkpoint_{label.replace('/', '_')}"
        + (f"_o{args.question_offset}" if args.question_offset else "")
        + ".json")
    done_rows, arm_metrics = [], None
    if ckpt.exists():
        try:
            data = json.load(open(ckpt, encoding="utf-8"))
            if data.get("turns") == args.turns and \
                    data.get("n_history") == len(history):
                done_rows = data["rows"]
                print(f"  resuming: {len(done_rows)} answers already banked")
        except (json.JSONDecodeError, OSError, KeyError):
            pass

    if not done_rows:
        if args.skip_ingest:
            print(f"  [{label}] skipping ingest (--skip-ingest)", flush=True)
        else:
            t_ing = time.perf_counter()
            await arm.ingest_conversation(history)
            print(f"  [{label}] ingested in {(time.perf_counter() - t_ing) / 60:.1f} min",
                  flush=True)
        done_rows = await answer_questions(arm, qa_pairs, args.question_offset,
                                           args.max_questions)
        arm_metrics = arm.metrics
        tmp = ckpt.with_suffix(".tmp")
        payload = {"turns": args.turns, "n_history": len(history),
                   "rows": done_rows,
                   "metrics": arm_metrics.to_dict() if arm_metrics else {},
                   "cost": getattr(arm, "cost_summary", lambda: {})()}
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(ckpt)
    else:
        m = json.load(open(ckpt, encoding="utf-8"))
        arm_metrics = ArmMetrics(arm_name=label)
        arm_metrics._latencies = [r["latency_ms"] for r in done_rows
                                  if r.get("latency_ms") is not None]
        arm_metrics._context_tokens = [r["context_tokens"] for r in done_rows
                                       if r.get("context_tokens") is not None]

    if not args.skip_judge and judge_provider is not None:
        scorable = [r for r in done_rows
                    if not r.get("error") and r.get("judge_correct") is None]
        if scorable:
            print(f"  [{label}] judging {len(scorable)} answers...", flush=True)
            verdicts = await judge_batch(
                items=[{"question": r["question"], "predicted": r["predicted"],
                        "gold_answer": r["gold_answer"]} for r in scorable],
                judge_provider=judge_provider, concurrency=8,
                on_progress=lambda d, t: print(f"    judged {d}/{t}"))
            for row, v in zip(scorable, verdicts):
                row["judge_correct"] = v.correct if v is not None else None
            payload = json.load(open(ckpt, encoding="utf-8"))
            payload["rows"] = done_rows
            ckpt.with_suffix(".tmp").write_text(
                json.dumps(payload, indent=2), encoding="utf-8")
            ckpt.with_suffix(".tmp").replace(ckpt)

    cost = getattr(arm, "cost_summary", lambda: {})()
    extra = {"question_offset": args.question_offset}
    if "memory_ops" in cost:
        extra["backboard_memory_ops"] = cost["memory_ops"]
        # ops x published prices: Pro $0.01, Lite $0.0039 — reported both ways
        # so the comparison table can show either tier's bill.
        extra["backboard_cost_usd_pro_ops"] = round(cost["memory_ops"] * 0.01, 2)
        extra["backboard_cost_usd_lite_ops"] = round(cost["memory_ops"] * 0.0039, 2)
    if arm_metrics is not None and hasattr(arm_metrics, "to_dict"):
        pass  # metrics live in the checkpoint; the summary reads token totals
    summary = summarize(label, model_id, done_rows, arm_metrics, extra)
    return {"summary": summary, "rows": done_rows}


async def run(args: argparse.Namespace) -> None:
    if args.smoke:
        args.turns, args.max_questions = 10, 3
        args.models = args.models.split(",")[0]
        args.conversations = 1
        print("SMOKE RUN: 10 turns, 3 questions, 1 model, all arms")

    conversations = load_locomo()
    if args.conversation_id:
        conv = next((c for c in conversations
                     if c.sample_id == args.conversation_id), None)
        if conv is None:
            raise SystemExit(f"no conversation id {args.conversation_id}; "
                             f"have {[c.sample_id for c in conversations]}")
        convs = [conv]
    else:
        convs = conversations[:args.conversations]

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    limiter = RateLimiter()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    judge_provider = None

    all_summaries = []
    for model_id in models:
        for conv in convs:
            history = truncate_history(conv, args.turns)
            qa_pairs = conv.qa_pairs
            # with a question-offset, --max-questions is the absolute end
            # index, not a prefix slice — that's how offset processes
            # partition one QA list between them
            if args.max_questions and not args.question_offset:
                qa_pairs = qa_pairs[:args.max_questions]

            llm_provider = RetryingLLMProvider(
                create_llm_provider(f"{args.provider}/{model_id}"), limiter)
            # The .env's NMAFC_EMBEDDING_DIM (1536) matches the dead azure
            # embedder; the local fastembed default is 384. nmafc reads the
            # dim from the env at store-creation time, so it must agree with
            # the embedder actually in use or lancedb rejects every query.
            if args.embedding.startswith("fastembed/BAAI/bge-small"):
                os.environ["NMAFC_EMBEDDING_DIM"] = "384"
            embedding_provider = create_embedding_provider(args.embedding)
            if not args.skip_judge:
                # cross-judge: the other model grades this run, so no model
                # ever marks its own homework. --judge overrides for a fixed
                # third model.
                judge_str = args.judge or next(
                    (m for m in models if m != model_id), model_id)
                judge_provider = RetryingLLMProvider(
                    create_llm_provider(f"{args.judge_provider}/{judge_str}"),
                    RateLimiter())
                print(f"judge for {model_id}: {judge_str}")

            for arm_name in [a.strip() for a in args.arms.split(",") if a.strip()]:
                res = await run_one(arm_name, model_id, conv, history,
                                    qa_pairs, args, llm_provider,
                                    embedding_provider, judge_provider,
                                    output_dir)
                all_summaries.append(res["summary"])
                offset = res["summary"].get("question_offset", 0)
                rows_path = output_dir / (
                    f"rows_{res['summary']['arm'].replace('/', '_')}"
                    + (f"_o{offset}" if offset else "")
                    + ".json")
                rows_path.write_text(json.dumps(res, indent=2),
                                     encoding="utf-8")

    # final comparison table
    (output_dir / "summary.json").write_text(
        json.dumps(all_summaries, indent=2), encoding="utf-8")
    print(f"\n{'=' * 78}\n  NMAFC vs BACKBOARD — {args.turns} turns\n{'=' * 78}")
    hdr = f"{'Arm':<28} {'F1':>7} {'Judge':>7} {'Tokens':>10} {'Ctx/Q':>8} {'ms/Q':>7}"
    print(hdr)
    print("-" * 78)
    for s in all_summaries:
        j = f"{s['judge_accuracy']:.3f}" if s["judge_accuracy"] is not None else "—"
        ops = f"  ops={s['backboard_memory_ops']}" \
            if "backboard_memory_ops" in s else ""
        print(f"{s['arm']:<28} {s['f1_overall']:>7.3f} {j:>7} "
              f"{s['total_tokens']:>10,} {s['avg_context_tokens']:>8.0f} "
              f"{s['avg_latency_ms']:>7.0f}{ops}")
    print(f"\nresults in {output_dir.resolve()}")


def main() -> None:
    args = parse_args()
    if ("mem0" in [a.strip() for a in args.arms.split(",")]
            and os.environ.get("NMAFC_MEM0_STORE") != "qdrant"):
        # Windows: chroma's native libraries (hnswlib) must load BEFORE any
        # asyncio proactor loop starts. Initializing them in-loop segfaults —
        # chromadb 1.5.9 crashes in its Rust _add, 0.5.23 in segment init
        # (both pinned via faulthandler, 6 Nov 2026). A throwaway client
        # pre-loads every native lib; the in-loop client then reuses them.
        import tempfile
        import chromadb
        chromadb.PersistentClient(
            path=os.path.join(tempfile.gettempdir(), "chroma_preload"))
        print("chroma native libs preloaded (pre-loop)", flush=True)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
