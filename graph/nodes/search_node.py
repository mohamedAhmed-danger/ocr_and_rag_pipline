from typing import List, Optional
from graph.state import LabGraphState
from models.models import RefinedLabQuery, LabQueryResult
from search.fuzzy_search import FuzzySearch
from search.semantic_search import SemanticSearch

# Module-level instances loaded ONCE for performance across loop iterations
_fuzzy_service: Optional[FuzzySearch] = None
_semantic_service: Optional[SemanticSearch] = None

def get_search_services():
    global _fuzzy_service, _semantic_service
    if _fuzzy_service is None:
        _fuzzy_service = FuzzySearch()
    if _semantic_service is None:
        _semantic_service = SemanticSearch()
    return _fuzzy_service, _semantic_service

def search_node(state: LabGraphState) -> LabGraphState:
    """
    Graph Node: Runs RapidFuzz fuzzy search on original OCR text AND
    Gemini FAISS semantic search on refined query for EVERY OCR test.
    Keeps each test's retrieval results completely separated.
    """
    refined_queries: List[RefinedLabQuery] = state.get("refined_queries", [])
    print(f"[SEARCH NODE] Running search for {len(refined_queries)} refined OCR test items...")

    fuzzy_service, semantic_service = get_search_services()
    search_results: List[LabQueryResult] = []

    for item in refined_queries:
        original = item.original_query
        refined = item.refined_query
        aliases = item.aliases
        description = item.description

        print(f"  Searching for test: '{original}'...")

        # 1. RapidFuzz Search using original raw OCR text
        fuzzy_results = fuzzy_service.search(original_query=original)
        print(f"    -> Fuzzy candidates: {len(fuzzy_results)}")

        # 2. Semantic Search using refined query + aliases + description
        semantic_results = semantic_service.search(
            refined_query=refined,
            aliases=aliases,
            description=description
        )
        print(f"    -> Semantic candidates: {len(semantic_results)}")

        # 3. Store per-test search result bundle preserving grouping
        bundle = LabQueryResult(
            original_query=original,
            refined_query=refined,
            aliases=aliases,
            description=description,
            fuzzy_results=fuzzy_results,
            semantic_results=semantic_results
        )
        search_results.append(bundle)

    state["search_results"] = search_results
    return state
