import os
import json
import faiss
import numpy as np
from typing import List, Dict, Tuple, Optional

class FAISSVectorStore:
    def __init__(
        self,
        index_path: Optional[str] = None,
        metadata_path: Optional[str] = None
    ):
        self.index_path = index_path or os.environ.get("FAISS_INDEX_PATH", "indexes/labs.faiss")
        self.metadata_path = metadata_path or os.environ.get("FAISS_METADATA_PATH", "indexes/labs_metadata.json")
        self.index: Optional[faiss.Index] = None
        self.position_to_lab_id: List[int] = []

    def build_index(self, embeddings: List[List[float]], lab_ids: List[int]):
        """
        Build FAISS IndexFlatIP (cosine similarity after L2 normalization)
        and map position index -> lab_id.
        """
        if not embeddings or len(embeddings) != len(lab_ids):
            raise ValueError("Embeddings and lab_ids must be non-empty and equal in length.")

        vectors = np.array(embeddings, dtype=np.float32)
        
        # Normalize vectors for cosine similarity search
        faiss.normalize_L2(vectors)
        
        dimension = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(vectors)
        self.position_to_lab_id = list(lab_ids)
        print(f"Built FAISS index with {self.index.ntotal} vectors of dimension {dimension}.")

    def save(self, index_path: Optional[str] = None, metadata_path: Optional[str] = None):
        """Save FAISS index binary file and metadata JSON file."""
        idx_path = index_path or self.index_path
        meta_path = metadata_path or self.metadata_path

        if self.index is None:
            raise ValueError("Cannot save an uninitialized FAISS index.")

        os.makedirs(os.path.dirname(idx_path) or '.', exist_ok=True)
        os.makedirs(os.path.dirname(meta_path) or '.', exist_ok=True)

        faiss.write_index(self.index, idx_path)
        
        meta_data = {
            "position_to_lab_id": self.position_to_lab_id,
            "total_records": len(self.position_to_lab_id)
        }
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta_data, f, indent=2)

        print(f"Saved FAISS index to {idx_path} and metadata to {meta_path}")

    def load(self, index_path: Optional[str] = None, metadata_path: Optional[str] = None) -> bool:
        """Load existing FAISS index and metadata JSON file."""
        idx_path = index_path or self.index_path
        meta_path = metadata_path or self.metadata_path

        if not os.path.exists(idx_path) or not os.path.exists(meta_path):
            print(f"FAISS index file ({idx_path}) or metadata file ({meta_path}) not found.")
            return False

        self.index = faiss.read_index(idx_path)
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta_data = json.load(f)
            self.position_to_lab_id = meta_data.get("position_to_lab_id", [])

        print(f"Loaded FAISS index with {self.index.ntotal} vectors and {len(self.position_to_lab_id)} metadata entries.")
        return True

    def search(self, query_vector: List[float], top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Search FAISS index with a single query embedding vector.
        Returns list of tuples: (lab_id, similarity_score)
        """
        if self.index is None:
            raise ValueError("FAISS index is not loaded or built.")

        if not query_vector:
            return []

        q_arr = np.array([query_vector], dtype=np.float32)
        faiss.normalize_L2(q_arr)

        top_k = min(top_k, self.index.ntotal)
        if top_k <= 0:
            return []

        scores, indices = self.index.search(q_arr, top_k)
        
        results = []
        for score, pos in zip(scores[0], indices[0]):
            if pos >= 0 and pos < len(self.position_to_lab_id):
                lab_id = self.position_to_lab_id[pos]
                results.append((lab_id, float(score)))

        return results
