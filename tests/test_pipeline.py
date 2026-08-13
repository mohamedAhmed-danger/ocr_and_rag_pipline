import os
import sys
import json
import unittest
from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.models import RefinedLabQuery, LabQueryResult, MatchedLab, LabResponse
from graph import LabRAGGraph
from search.fuzzy_search import FuzzySearch
from search.semantic_search import SemanticSearch
from search.embeddings import EmbeddingService
from search.vector_store import FAISSVectorStore

load_dotenv()

class TestMultiLabRAGPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Ensure database and vector store exist or have baseline entries for testing
        cls.graph = LabRAGGraph()

    def test_multi_lab_query_separation(self):
        """Test that multiple lab queries are processed and returned independently without score fusion or merging."""
        ocr_inputs = ["Creatnine", "Hb A1c", "ALT", "AST", "Urea"]
        
        final_state = self.graph.run(ocr_inputs)
        
        # Verify ocr_tests matches input
        self.assertEqual(len(final_state["ocr_tests"]), 5)
        self.assertEqual(final_state["ocr_tests"], ocr_inputs)

        # Verify refined queries exist for each test
        refined = final_state.get("refined_queries", [])
        self.assertEqual(len(refined), 5)
        for i, ref in enumerate(refined):
            self.assertEqual(ref.original_query, ocr_inputs[i])
            self.assertTrue(len(ref.refined_query) > 0)
            self.assertIsInstance(ref.aliases, list)

        # Verify search results are grouped per test
        search_results = final_state.get("search_results", [])
        self.assertEqual(len(search_results), 5)
        for i, s_res in enumerate(search_results):
            self.assertEqual(s_res.original_query, ocr_inputs[i])
            self.assertIsInstance(s_res.fuzzy_results, list)
            self.assertIsInstance(s_res.semantic_results, list)

        # Verify final matched labs contain entry for each test
        matched_labs = final_state.get("labs", [])
        self.assertEqual(len(matched_labs), 5)
        matched_queries = [m.original_query for m in matched_labs]
        self.assertEqual(matched_queries, ocr_inputs)

        print("\n--- Test Verification Summary ---")
        for m in matched_labs:
            print(f"Original: '{m.original_query}' -> Matched: '{m.canonical_name}' (ID: {m.lab_id}, Confidence: {m.confidence})")
            print(f"Reason: {m.reason}\n")

if __name__ == "__main__":
    unittest.main()
