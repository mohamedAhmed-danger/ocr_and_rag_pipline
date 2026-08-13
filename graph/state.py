from typing import TypedDict, List, Dict, Any
from models.models import RefinedLabQuery, LabQueryResult, MatchedLab

class LabGraphState(TypedDict):
    ocr_text: str
    ocr_tests: List[str]
    refined_queries: List[RefinedLabQuery]
    search_results: List[LabQueryResult]
    labs: List[MatchedLab]
    step_usages: List[Dict[str, Any]]