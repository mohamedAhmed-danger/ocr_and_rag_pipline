import os
import json
import sys
from typing import List, Dict, Any, Tuple
from dotenv import load_dotenv
from google import genai
from google.genai import types

from graph.state import LabGraphState
from models.models import LabQueryResult, MatchedLab, LabResponse
from utils.pricing import calc_usage

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

# Standardized model & thinking level for response reasoning node
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
THINKING_LEVEL = "minimal"

RESPONSE_SYSTEM_PROMPT = """You are an expert laboratory data integration LLM.
Your task is to identify the correct canonical laboratory test for each detected OCR query.

You will receive retrieval evidence for one or more OCR lab test queries.
For each OCR test query, you are provided:
- original_query
- refined_query & aliases & description
- fuzzy_results (RapidFuzz candidates with fuzzy scores)
- semantic_results (FAISS embedding candidates with semantic similarity scores)

Rules:
1. Reason over each OCR test query independently.
2. Select the canonical laboratory test ONLY from the candidate options provided in fuzzy_results or semantic_results for THAT SPECIFIC query. Never borrow a candidate that appeared under a different query's results.
3. Do NOT invent laboratory tests, IDs, or canonical names.
4. STRICT MATCH REQUIREMENT: only select a candidate if it is a direct, unambiguous match for the original_query -- either an exact abbreviation match, an exact name match, or a candidate whose fuzzy_score is 85+ AND whose meaning clearly matches the original_query. A high semantic_score alone is NOT sufficient justification if the test names are not clearly the same test.
5. If you are choosing between two visually/textually similar but MEDICALLY DIFFERENT tests (for example: Iron vs Ferritin, TIBC vs UIBC, ALT vs AST, Urea vs Uric Acid), and the original_query does not clearly and unambiguously indicate which one, return lab_id = -1, canonical_name = "No Match Found", confidence = 0.0, and explain the ambiguity in reason. Do NOT guess between medically distinct tests.
6. When uncertain or when evidence is weak/indirect, prefer returning "No Match Found" over selecting a plausible-but-unconfirmed candidate. A missed test can be caught by a human reviewer; a wrong test cannot always be caught.
7. Return EXACTLY one MatchedLab object per original_query received -- no more, no fewer. Do not add extra tests that were not present in the input queries, even if a nearby candidate looks medically relevant or commonly ordered alongside the requested tests.
8. Evaluate both string similarity (fuzzy) and medical semantic meaning (semantic), but string/abbreviation exactness should be weighted more heavily than general topical similarity.
9. Return a structured list 'labs' containing a MatchedLab object for every input OCR query, and only for those queries.
"""

def _get_genai_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is required.")
    return genai.Client(api_key=api_key)

def format_search_results_prompt(search_results: List[LabQueryResult]) -> str:
    """Format all per-test search result bundles into a clean structured prompt."""
    prompt_lines = ["Here are the search results for all detected OCR test queries:\n"]

    for idx, item in enumerate(search_results, start=1):
        orig = item.original_query if isinstance(item, LabQueryResult) else item.get("original_query")
        ref = item.refined_query if isinstance(item, LabQueryResult) else item.get("refined_query")
        aliases = item.aliases if isinstance(item, LabQueryResult) else item.get("aliases", [])
        desc = item.description if isinstance(item, LabQueryResult) else item.get("description", "")
        fuzzy = item.fuzzy_results if isinstance(item, LabQueryResult) else item.get("fuzzy_results", [])
        semantic = item.semantic_results if isinstance(item, LabQueryResult) else item.get("semantic_results", [])

        prompt_lines.append(f"--- TEST {idx} ---")
        prompt_lines.append(f"Original Query: {orig}")
        prompt_lines.append(f"Refined Query:  {ref}")
        prompt_lines.append(f"Aliases:        {', '.join(aliases)}")
        prompt_lines.append(f"Description:    {desc}")
        
        prompt_lines.append("\nFuzzy Search Candidates:")
        if fuzzy:
            for f in fuzzy:
                prompt_lines.append(f"  - [Lab ID: {f.get('lab_id')}] Canonical Name: '{f.get('name')}' (Matched Term: '{f.get('matched_term')}', Fuzzy Score: {f.get('score')})")
        else:
            prompt_lines.append("  (No fuzzy matches)")

        prompt_lines.append("\nSemantic Search Candidates:")
        if semantic:
            for s in semantic:
                prompt_lines.append(f"  - [Lab ID: {s.get('lab_id')}] Canonical Name: '{s.get('name')}' (Aliases: {s.get('aliases')}, Semantic Score: {s.get('score')})")
                if s.get('description'):
                    prompt_lines.append(f"    Description: {s.get('description')[:120]}...")
        else:
            prompt_lines.append("  (No semantic matches)")

        prompt_lines.append("\n")

    return "\n".join(prompt_lines)

def response_node(state: LabGraphState) -> LabGraphState:
    """
    Graph Node: Receives ALL retrieval evidence per test, calls Gemini 3.1 Flash-Lite,
    and logs token usage & cost calculated via shared utils.pricing module.
    """
    search_results: List[LabQueryResult] = state.get("search_results", [])
    step_usages = state.get("step_usages", [])

    if not search_results:
        print("[RESPONSE NODE] Warning: No search results found in graph state.", flush=True)
        state["labs"] = []
        return state

    print(f"\n--------------------------------------------------", flush=True)
    print(f"[STEP 4: RESPONSE NODE] LLM reasoning with model {MODEL}...", flush=True)
    print(f"--------------------------------------------------", flush=True)

    formatted_evidence = format_search_results_prompt(search_results)
    full_prompt = f"{RESPONSE_SYSTEM_PROMPT}\n\n{formatted_evidence}"

    client = _get_genai_client()

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=full_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=LabResponse,
                thinking_config=types.ThinkingConfig(
                    thinking_level=THINKING_LEVEL
                ),
            ),
        )
        data = json.loads(response.text)
        raw_labs = data.get("labs", [])
        
        usage = calc_usage(response, f"Response Node ({MODEL})", MODEL)
        step_usages.append(usage)

        matched_labs: List[MatchedLab] = []
        for lab_dict in raw_labs:
            matched_labs.append(MatchedLab(
                original_query=lab_dict.get("original_query", ""),
                lab_id=int(lab_dict.get("lab_id", -1)),
                canonical_name=lab_dict.get("canonical_name", "Unknown"),
                confidence=float(lab_dict.get("confidence", 0.0)),
                reason=lab_dict.get("reason", "")
            ))
            
        print(f"  • Successfully reasoned over {len(matched_labs)} test(s) using {MODEL}", flush=True)
        print(f"  • Tokens: {usage['input_tokens']} in, {usage['output_tokens']} out (Total: {usage['total_tokens']}) | Cost: ${usage['total_cost']:.6f} USD", flush=True)

        state["labs"] = matched_labs
        state["step_usages"] = step_usages
        return state

    except Exception as e:
        print(f"[RESPONSE NODE ERROR] API Call Failed ({MODEL}): {e}", flush=True)

        # Heuristic fallback if LLM calls fail
        fallback_labs = []
        for item in search_results:
            orig = item.original_query if isinstance(item, LabQueryResult) else item.get("original_query")
            fuzzy = item.fuzzy_results if isinstance(item, LabQueryResult) else item.get("fuzzy_results", [])
            semantic = item.semantic_results if isinstance(item, LabQueryResult) else item.get("semantic_results", [])
            
            if fuzzy and fuzzy[0].get("score", 0) >= 80:
                best = fuzzy[0]
                fallback_labs.append(MatchedLab(
                    original_query=orig,
                    lab_id=best.get("lab_id"),
                    canonical_name=best.get("name"),
                    confidence=0.8,
                    reason="Matched based on high fuzzy string similarity score."
                ))
            elif semantic and semantic[0].get("score", 0) >= 0.7:
                best = semantic[0]
                fallback_labs.append(MatchedLab(
                    original_query=orig,
                    lab_id=best.get("lab_id"),
                    canonical_name=best.get("name"),
                    confidence=0.7,
                    reason="Matched based on semantic vector similarity."
                ))
            else:
                fallback_labs.append(MatchedLab(
                    original_query=orig,
                    lab_id=-1,
                    canonical_name="No Match Found",
                    confidence=0.0,
                    reason="Insufficient retrieval evidence."
                ))

        state["labs"] = fallback_labs
        state["step_usages"] = step_usages
        return state
