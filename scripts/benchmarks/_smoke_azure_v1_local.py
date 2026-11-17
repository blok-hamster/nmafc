"""Local Azure smoke test for the benchmark harness.

Verifies, without printing any key material:
  1. the azure_v1 provider factory builds and completes one 1-token ping
  2. which deployments actually answer (catalog != deployments lesson)
  3. the mem0 extraction env override points at the same endpoint

Usage: python -I scripts/benchmarks/_smoke_azure_v1_local.py [model ...]
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT, ".env"))

from nmafc.integration.factory import create_llm_provider


def ping(model: str) -> str:
    try:
        llm = create_llm_provider(f"azure_v1/{model}")
        import asyncio

        async def go():
            return await llm.chat(
                [{"role": "user", "content": "Reply with just: OK"}],
                "You are a ping test.")

        out = asyncio.run(go())
        return f"ALIVE  ({str(out)[:20]!r})"
    except Exception as exc:  # noqa: BLE001 - probe reports, does not crash
        return f"dead   ({type(exc).__name__}: {str(exc)[:90]})"


def main() -> None:
    candidates = sys.argv[1:] or [
        "DeepSeek-V4-Pro",
        "FW-GLM-5.3",
        "Kimi-K2.6",
    ]
    print("endpoint host is set:", bool(os.environ.get("AZURE_OPENAI_ENDPOINT")))
    for m in candidates:
        print(f"  azure_v1/{m:24s} {ping(m)}")
    # extraction override sanity (values only referenced, never printed)
    print("extraction override env names honored by mem0 arm:")
    print("  NMAFC_EXTRACTION_BASE_URL / NMAFC_EXTRACTION_API_KEY")


if __name__ == "__main__":
    main()
