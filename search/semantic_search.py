import os
import json
import sqlite3
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

from search.embeddings import EmbeddingService
from search.vector_store import FAISSVectorStore

load_dotenv()

class SemanticSearch:
    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[FAISSVectorStore] = None,
        db_path: Optional[str] = None
    ):
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or FAISSVectorStore()
        
        # Load FAISS index if not already loaded
        if self.vector_store.index is None:
            loaded = self.vector_store.load()
            if not loaded:
                print("Warning: FAISS VectorStore failed to load index.")

        self.db_path = db_path or os.environ.get("SQLITE_DATABASE_PATH", "instance/labs.db")

    def _get_lab_details_batch(self, lab_ids: List[int]) -> Dict[int, Dict[str, Any]]:
        """Fetch complete lab metadata records from SQLite DB by lab_ids."""
        if not lab_ids or not os.path.exists(self.db_path):
            return {}

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        placeholders = ",".join(["?"] * len(lab_ids))
        query = f"SELECT id, name, description, aliases, refined_query FROM labs WHERE id IN ({placeholders})"
        cursor.execute(query, lab_ids)
        rows = cursor.fetchall()
        conn.close()

        records = {}
        for row in rows:
            lab_id, name, description, aliases_str, refined_query = row
            aliases = []
            if aliases_str:
                try:
                    aliases = json.loads(aliases_str)
                except Exception:
                    aliases = [aliases_str]
            records[lab_id] = {
                "lab_id": lab_id,
                "name": name,
                "description": description or "",
                "aliases": aliases,
                "refined_query": refined_query or ""
            }
        return records

    def search(
        self,
        refined_query: str,
        aliases: List[str] = None,
        description: str = "",
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform semantic search for ONE OCR test using refined query, aliases, and description.
        Returns top K semantically similar lab candidates from FAISS & SQLite.
        """
        top_k = top_k or int(os.environ.get("SEMANTIC_TOP_K", 10))
        aliases = aliases or []

        # Construct combined query text for embedding
        query_parts = []
        if refined_query:
            query_parts.append(refined_query.strip())
        if aliases:
            query_parts.append(" ".join(aliases))
        if description:
            query_parts.append(description.strip())

        combined_text = " ".join(query_parts).strip()
        if not combined_text:
            return []

        # Generate query vector
        query_vector = self.embedding_service.embed_text(combined_text)

        # Search FAISS index
        faiss_results = self.vector_store.search(query_vector, top_k=top_k)
        if not faiss_results:
            return []

        lab_ids = [res[0] for res in faiss_results]
        lab_details = self._get_lab_details_batch(lab_ids)

        semantic_candidates = []
        for lab_id, score in faiss_results:
            details = lab_details.get(lab_id, {"lab_id": lab_id, "name": f"Lab #{lab_id}", "description": "", "aliases": []})
            semantic_candidates.append({
                "lab_id": lab_id,
                "name": details["name"],
                "description": details["description"],
                "aliases": details["aliases"],
                "score": round(float(score), 4),
                "source": "semantic"
            })

        return semantic_candidates
