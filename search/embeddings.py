import os
import time
from typing import List
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

class EmbeddingService:
    def __init__(self, model_name: str = None, api_key: str = None):
        self.model_name = model_name or os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable is required for EmbeddingService.")
        
        self.client = genai.Client(api_key=self.api_key)

    def _call_embed_with_fallback(self, contents: str | List[str]):
        models_to_try = [self.model_name, "gemini-embedding-001", "gemini-embedding-2", "gemini-embedding-2-preview"]
        
        last_error = None
        for model in models_to_try:
            if not model:
                continue
            try:
                response = self.client.models.embed_content(
                    model=model,
                    contents=contents,
                )
                return response
            except Exception as e:
                last_error = e
                if "404" in str(e) or "NOT_FOUND" in str(e):
                    continue
                time.sleep(1.0)
                
        raise RuntimeError(f"All Gemini embedding models failed. Last error: {last_error}")

    def embed_text(self, text: str) -> List[float]:
        """Generate embedding vector for a single string."""
        if not text or not text.strip():
            text = "empty"
        
        response = self._call_embed_with_fallback(text)
        
        if hasattr(response, 'embeddings') and response.embeddings:
            return response.embeddings[0].values
        elif hasattr(response, 'embedding') and response.embedding and hasattr(response.embedding, 'values'):
            return response.embedding.values
        else:
            raise RuntimeError(f"Unexpected embedding response format from Gemini: {response}")

    def embed_texts(self, texts: List[str], batch_size: int = 20, max_retries: int = 3) -> List[List[float]]:
        """Generate embedding vectors for a batch of strings."""
        if not texts:
            return []

        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            clean_batch = [t if (t and t.strip()) else "empty" for t in batch]
            
            try:
                response = self._call_embed_with_fallback(clean_batch)
                
                batch_vectors = []
                if hasattr(response, 'embeddings') and response.embeddings:
                    for emb in response.embeddings:
                        batch_vectors.append(emb.values)
                elif hasattr(response, 'embedding') and response.embedding:
                    batch_vectors.append(response.embedding.values)
                
                if len(batch_vectors) == len(batch):
                    all_embeddings.extend(batch_vectors)
                else:
                    item_vectors = [self.embed_text(t) for t in clean_batch]
                    all_embeddings.extend(item_vectors)
            except Exception as e:
                print(f"Warning: batch embedding error ({e}), processing item by item...", flush=True)
                item_vectors = [self.embed_text(t) for t in clean_batch]
                all_embeddings.extend(item_vectors)

        return all_embeddings
