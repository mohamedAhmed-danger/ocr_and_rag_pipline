import os
import json
import sys
import asyncio
from typing import List, Dict, Any, Tuple
from dotenv import load_dotenv
from google import genai
from google.genai import types

from graph.state import LabGraphState
from models.models import RefinedLabQuery
from utils.pricing import calc_usage

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

# Standardized model & thinking level for query refinement node
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
THINKING_LEVEL = "minimal"

REFINEMENT_PROMPT = """You are an expert medical lab test query refinement system.
For the given raw OCR lab test query:
1. Provide 'original_query' exactly as passed.
2. Provide 'refined_query': a search-oriented expansion containing canonical names, search terms, and medical concepts.
3. Provide 'aliases': list of realistic alternative names, abbreviations, and common naming variants.
4. Provide 'description': concise medical description explaining what this test measures or assesses.

Raw OCR query: "{ocr_test}"
"""

def _get_genai_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is required.")
    return genai.Client(api_key=api_key)

async def refine_single_query(client, ocr_test: str) -> Tuple[RefinedLabQuery, Dict[str, Any]]:
    """
    Async query refinement call for a single raw OCR lab test query string using Gemini 3.1 Flash-Lite.
    Uses async client method `client.aio.models.generate_content`.
    """
    prompt = REFINEMENT_PROMPT.format(ocr_test=ocr_test.strip())
    test_tag = f"[Refine: '{ocr_test.strip()}']"
    
    try:
        response = await client.aio.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=RefinedLabQuery,
                thinking_config=types.ThinkingConfig(
                    thinking_level=THINKING_LEVEL
                ),
            ),
        )
        data = json.loads(response.text)
        usage = calc_usage(response, f"Refine Query ('{ocr_test.strip()}')", MODEL)
        
        refined_item = RefinedLabQuery(
            original_query=ocr_test.strip(),
            refined_query=data.get("refined_query", ocr_test.strip()),
            aliases=data.get("aliases", []),
            description=data.get("description", "")
        )

        print(f"  {test_tag} Refined -> '{refined_item.refined_query}'", flush=True)
        print(f"  {test_tag} Tokens: {usage['input_tokens']} in, {usage['output_tokens']} out (Total: {usage['total_tokens']}) | Cost: ${usage['total_cost']:.6f} USD", flush=True)

        return refined_item, usage

    except Exception as e:
        print(f"  {test_tag} ERROR API Call Failed ({MODEL}): {e}", flush=True)
        # Per-test fallback so a single failed test call does not crash concurrent gather
        fallback_item = RefinedLabQuery(
            original_query=ocr_test.strip(),
            refined_query=ocr_test.strip().lower(),
            aliases=[ocr_test.strip()],
            description=f"Laboratory test query for {ocr_test.strip()}"
        )
        fallback_usage = {
            "step": f"Refine Query ('{ocr_test.strip()}') [Failed]",
            "model": MODEL,
            "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0,
            "total_tokens": 0, "input_cost": 0.0, "output_cost": 0.0, "total_cost": 0.0
        }
        return fallback_item, fallback_usage

async def query_refinement_node(state: LabGraphState) -> LabGraphState:
    """
    Async Graph Node: Concurrently refines ALL OCR lab test strings using asyncio.gather.
    """
    ocr_tests = state.get("ocr_tests", [])
    if not ocr_tests and state.get("ocr_text"):
        ocr_tests = [line.strip() for line in state["ocr_text"].split("\n") if line.strip()]

    print(f"\n--------------------------------------------------", flush=True)
    print(f"[STEP 2: QUERY REFINEMENT NODE] Concurrently refining {len(ocr_tests)} test(s) using {MODEL}...", flush=True)
    print(f"--------------------------------------------------", flush=True)

    client = _get_genai_client()
    tasks = [refine_single_query(client, test_str) for test_str in ocr_tests if test_str and test_str.strip()]

    if not tasks:
        state["refined_queries"] = []
        return state

    # Execute all per-test refinement calls concurrently
    results = await asyncio.gather(*tasks)

    refined_queries: List[RefinedLabQuery] = []
    step_usages = state.get("step_usages", [])

    for refined_item, usage in results:
        refined_queries.append(refined_item)
        step_usages.append(usage)

    state["refined_queries"] = refined_queries
    state["step_usages"] = step_usages
    return state
