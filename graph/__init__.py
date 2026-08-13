import asyncio
from typing import List, Union
from graph.state import LabGraphState
from graph.nodes.query_refind_node import query_refinement_node
from graph.nodes.search_node import search_node
from graph.nodes.response_node import response_node

class LabRAGGraph:
    """
    State Graph execution runner for the OCR + RAG pipeline.
    
    Pipeline Steps:
    1. Input raw OCR test queries list (or single OCR text block)
    2. query_refinement_node: Async concurrent Gemini 3.1 Flash-Lite query expansion per test
    3. search_node: RapidFuzz fuzzy search + Gemini FAISS semantic search per test
    4. response_node: Gemini 3.1 Flash-Lite final reasoning over all retrieval evidence
    """
    def __init__(self):
        self.refinement_node = query_refinement_node
        self.search_node = search_node
        self.response_node = response_node

    def run(self, ocr_input: Union[List[str], str]) -> LabGraphState:
        if isinstance(ocr_input, str):
            ocr_tests = [t.strip() for t in ocr_input.split("\n") if t.strip()]
            ocr_text = ocr_input
        else:
            ocr_tests = [t.strip() for t in ocr_input if t and t.strip()]
            ocr_text = "\n".join(ocr_tests)

        initial_state: LabGraphState = {
            "ocr_text": ocr_text,
            "ocr_tests": ocr_tests,
            "refined_queries": [],
            "search_results": [],
            "labs": [],
            "step_usages": []
        }

        print(f"\n==========================================")
        print(f"[GRAPH RUN] Starting pipeline for {len(ocr_tests)} test(s): {ocr_tests}")
        print(f"==========================================")

        # Step 1: Query Refinement Node (Async Concurrent Execution)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # If already inside an active asyncio event loop, run as task or in thread
            import nest_asyncio
            nest_asyncio.apply()
            state_after_refine = asyncio.run(self.refinement_node(initial_state))
        else:
            state_after_refine = asyncio.run(self.refinement_node(initial_state))

        # Step 2: Search Node
        state_after_search = self.search_node(state_after_refine)

        # Step 3: Response Node
        final_state = self.response_node(state_after_search)

        print(f"==========================================")
        print(f"[GRAPH RUN COMPLETE] Identified {len(final_state.get('labs', []))} final lab test matches.")
        print(f"==========================================\n")

        return final_state

__all__ = ["LabRAGGraph", "LabGraphState"]
