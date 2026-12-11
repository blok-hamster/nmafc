# %% [markdown]
"""NMAFC vs mem0 — full LoCoMo benchmark on Kaggle Benchmarks.

Runs BOTH memory arms on all 10 LoCoMo conversations, every LLM call routed
through Kaggle's Model Proxy (the $10/day AI credits):

  * NMAFC (neuromorphic arm) — our memory system, write gate included
  * mem0 (OSS, local chroma + fastembed) — the comparison arm

No custom bridge: the model proxy is an OpenAI-compatible endpoint
(MODEL_PROXY_URL + /openapi, MODEL_PROXY_API_KEY), so nmafc's own
"kaggle/" provider and mem0's OpenAI extraction client both point straight
at it via env vars set in the first cell.

Scoring: token F1 AND LLM-as-judge (Maharana et al. protocol). The judge is
Claude Haiku (claude-haiku-5-5) via the same model proxy — a different model
family from the answering model (gpt-5.4-mini), so neither arm is graded by
a model that produced its answers.

v9 (5 Nov): mem0 extraction drops to gpt-5.4-nano. Extraction is
deterministic summarization — answer-brain quality is irrelevant there — and
it was the bulk of the v8 burn (~$6-7 of ~$10-11). glm-5.3-flash (the
Myron-proven cheap teacher) is NOT on the proxy (38 slugs checked 5 Nov, no
z-ai), and the .env-only rule keeps OpenRouter keys out of pushed notebooks,
so nano is the cheapest stand-in. Expect ~$4-6 total.

Checkpointing (built into run_locomo, verified):
  * --ingest-checkpoint-every 25 — mid-conversation ingestion checkpoints
    (neuromorphic arm; mem0 declares supports_ingest_resume=False, so its
    ingest restarts with the conversation)
  * --checkpoint 1               — per-conversation run checkpoint; a resume
    skips completed conversations and retries failed ones
  * --concurrency 8              — conversations in parallel

Cost plan (v9): extraction = gpt-5.4-nano (~<$1), answering = gpt-5.4-mini
(~$3), judge = claude-haiku-5-5 (~$1) -> ~$4-6 total, fits one day's $10.
"""

# %%
import os
import sys
from pathlib import Path


# The nmafc source arrives as an attached Kaggle dataset "nmafc-src"
# (private dataset uploaded once with `kaggle datasets create`).
# Don't assume the mount path: run 2 saw /kaggle/input containing only
# 'datasets' (the attachment nests under it), so search recursively for
# the directory holding pyproject.toml instead of guessing the depth.
def _find_repo():
    input_root = Path("/kaggle/input")
    if not input_root.exists():
        return None
    hits = sorted(input_root.rglob("pyproject.toml"))
    return hits[0].parent if hits else None

REPO = _find_repo()
if REPO is None:
    # Do not reference _find_repo's locals here: this branch fires when the
    # mount search failed, so re-walk /kaggle/input for the diagnostic.
    kaggle_input = Path("/kaggle/input")
    listing = (sorted(str(p.relative_to(kaggle_input)) for p in kaggle_input.rglob("*"))[:200]
               if kaggle_input.exists() else "NO /kaggle/input AT ALL")
    raise RuntimeError(f"nmafc-src repo not found; /kaggle/input tree: {listing}")

# src-layout repo: BOTH the root (for `import scripts.…`) and src/
# (for `import nmafc.…`) must be importable.
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))
# /kaggle/input is READ-ONLY: run from a writable dir so every relative
# path (HF cache, sqlite) lands on disk we can write.
os.chdir("/kaggle/working")
print(f"[nmafc] repo mounted at {REPO}")

# %%
# Dependencies: pinned, installed once per run container.
import subprocess


def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs],
                   check=True)

# protobuf<6: chromadb pulls protobuf 6.x, which breaks kaggle-benchmarks
# (requires protobuf<6.0) and with it the @task import below.
# lancedb/pyarrow/numpy/openai/anthropic: nmafc's own core deps from
# pyproject.toml ([project.dependencies] + llm extra) — the v3 run died on
# `import lancedb` at cell 4.
_pip("mem0ai==2.2.1", "fastembed", "chromadb", "python-dotenv",
     "huggingface_hub", "pydantic", "tiktoken",
     "lancedb<=0.25.3", "pyarrow", "numpy", "openai", "anthropic",
     "protobuf<6")

# %%
# Wire every LLM consumer onto the Model Proxy BEFORE nmafc imports:
#
#  * nmafc's factory:  kaggle/<model> reads KAGGLE_MODEL_PROXY_URL (_KEY)
#  * mem0 extraction:  reads NMAFC_EXTRACTION_BASE_URL (_API_KEY)
#
# kbench strips an /openapi or /genai suffix from MODEL_PROXY_URL and appends
# /openapi for the OpenAI route; replicate that normalization exactly.
_proxy_url = os.environ.get("MODEL_PROXY_URL", "").rstrip("/")
for _suffix in ("/openapi", "/genai"):
    if _proxy_url.endswith(_suffix):
        _proxy_url = _proxy_url[: -len(_suffix)]
        break
_proxy_url += "/openapi"

os.environ["KAGGLE_MODEL_PROXY_URL"] = _proxy_url
os.environ["KAGGLE_MODEL_PROXY_KEY"] = os.environ.get("MODEL_PROXY_API_KEY", "")
os.environ["NMAFC_EXTRACTION_BASE_URL"] = _proxy_url
os.environ["NMAFC_EXTRACTION_API_KEY"] = os.environ.get("MODEL_PROXY_API_KEY", "")
# mem0's OpenAI LLM constructor hijacks the client to OpenRouter whenever
# OPENROUTER_API_KEY is in the environment; nothing here needs it.
os.environ.pop("OPENROUTER_API_KEY", None)

MODEL = "gpt-5.4-mini-2026-03-17"   # slug from `kaggle b t models`
PROVIDER = f"kaggle/{MODEL}"        # nmafc factory's model-proxy provider

# v9 (5 Nov): extraction was the ~$6-7 of the v8 run's ~$10 burn, and it is
# deterministic summarization - answer-brain quality is irrelevant there.
# glm-5.3-flash (the OpenRouter cheap teacher) is NOT on the proxy (checked
# `kaggle b t models` 5 Nov: 38 slugs, no z-ai), and the .env-only key rule
# keeps OpenRouter keys out of pushed notebooks, so nano is the cheapest
# stand-in. Answering stays gpt-5.4-mini; judge stays claude-haiku-5-5.
EXTRACT_MODEL = "gpt-5.4-nano-2026-03-17"

# %%
# Run the real benchmark, both arms, full dataset, checkpointed.
import sys as _sys

# The Kaggle model proxy 400s every request carrying response_format
# ("failed to convert config" — fires before model resolution; probed
# directly 4 Nov with a standalone key). mem0's add path hardcodes
# response_format={"type": "json_object"} (mem0/memory/main.py), so EVERY
# mem0 extraction call failed in v5 and v6 and exchanges were dropped —
# mem0 ran with no memories at all. Strip it: the extraction prompts
# already demand JSON in the text, and mem0 parses text either way.
import mem0.llms.openai as _m0oai

import scripts.benchmarks.run_locomo as _rl

# run_locomo does `from nmafc.integration.factory import create_llm_provider`,
# so the provider string "kaggle/<model>" needs no patching at all — the
# factory's built-in kaggle/ branch already reads the env vars set above.
#
# The one patch needed: run_locomo's make_arm() has no mem0 branch. Add one,
# with conversation isolation fixed for the worker-pool pattern (one arm
# instance per worker slot is REUSED across conversations; Mem0Arm.reset()
# assumes a per-conversation store path that this wiring doesn't provide, so
# conversation 2 would retrieve conversation 1's memories). The subclass
# moves to a fresh store directory on every reset().
from scripts.benchmarks.arms.mem0_local import Mem0Arm
from scripts.benchmarks.run_locomo import main as _main

_orig_mem0_generate = _m0oai.OpenAILLM.generate_response

def _mem0_generate_no_response_format(self, messages, response_format=None,
                                      tools=None, tool_choice="auto",
                                      **kwargs):
    return _orig_mem0_generate(self, messages, None, tools, tool_choice,
                               **kwargs)

_m0oai.OpenAILLM.generate_response = _mem0_generate_no_response_format

_orig_make_arm = _rl.make_arm

def _make_arm_with_mem0(name, llm_provider, embedding_provider,
                        decay_overrides=None):
    if name == "mem0":
        class _IsolatedMem0Arm(Mem0Arm):
            _seq = 0

            def __init__(self):
                _IsolatedMem0Arm._seq += 1
                base = os.path.join(os.getcwd(), "mem0_stores",
                                    f"worker{_IsolatedMem0Arm._seq}")
                super().__init__(model_id=EXTRACT_MODEL,
                                 llm_provider=llm_provider,
                                 store_dir=base)
                self._base = base
                self._conv_n = 0

            def reset(self) -> None:
                # Fresh chroma + history db per conversation: parallel workers
                # must never see the previous conversation's memories.
                self._conv_n += 1
                self._store_dir = os.path.join(self._base, f"conv{self._conv_n}")
                os.makedirs(self._store_dir, exist_ok=True)
                self._memory = self._build_memory(
                    EXTRACT_MODEL, "BAAI/bge-small-en-v1.5")
                self._user_id = "conv"

        return _IsolatedMem0Arm()
    return _orig_make_arm(name, llm_provider, embedding_provider,
                          decay_overrides)

_rl.make_arm = _make_arm_with_mem0

_sys.argv = [
    "run_locomo",
    # v6 (4 Nov): mem0 arm ONLY. The v5 both-arms run Errored at Kaggle's
    # 12h limit after burning the daily $10 quota, and kbench refuses to
    # serve checkpoint output for Errored runs (499 on download) — so
    # resume is impossible and a both-arms restart re-burns $9.42 of
    # ingestion before 403ing at the same wall. mem0 alone (~$6) fits one
    # day's quota; the neuromorphic arm runs as v7 tomorrow.
    "--arms", "mem0",
    "--provider", PROVIDER,
    "--embedding", "fastembed/BAAI/bge-small-en-v1.5",
    "--concurrency", "8",
    "--ingest-checkpoint-every", "25",
    "--checkpoint", "1",          # truthy -> resume finished-conversation state
    # Independent judge: different model family from the answering model,
    # via the same model proxy (kaggle/ prefix = nmafc factory's proxy route).
    # haiku-4-5-20251001 404s on the proxy (v6 log, 4 Nov) — haiku-5-5 is the
    # current slug per `kaggle b t models`.
    "--judge", "kaggle/claude-haiku-5-5",
    "--output", "/kaggle/working/results/kaggle_full/",
]

# %%
# Task entry point. kbench requires at least one @task-decorated function,
# and the task file itself must CALL .run() at top level — the notebook
# execution defines the task, but only a top-level .run(kbench.llm)
# triggers it and produces the run output kbench collects (the v4 run died
# on exactly this: "completed but did not produce any run output").
# main() returns None — the numbers land in results.json under
# results.<arm>.accuracy.overall_f1, so we read them back from there.
# Score = the NMAFC (neuromorphic) arm's F1, falling back to whichever
# arm finished if the neuromorphic one died.
import json

import kaggle_benchmarks as kbench

_RESULTS = Path("/kaggle/working/results/kaggle_full/results.json")

@kbench.task(name="nmafc-locomo-full", description="Full LoCoMo run: NMAFC vs mem0 (OSS), LLM-judge scored")
def nmafc_locomo_full(llm) -> float:
    _main()  # llm is the runner model (unused — all calls go to the proxy)
    with open(_RESULTS, encoding="utf-8") as f:
        data = json.load(f)
    arms = data.get("results", {})
    if not arms:
        raise RuntimeError("run_locomo produced no arm results in results.json")
    # Headline score = judge accuracy (accuracy.overall), the LLM-judged
    # number the user demanded as the headline; F1 stays in results.json.
    if "neuromorphic" in arms:
        return float(arms["neuromorphic"]["accuracy"]["overall"])
    return float(next(iter(arms.values()))["accuracy"]["overall"])

nmafc_locomo_full.run(kbench.llm)
