import os
import sys
import json
import sqlite3
import argparse
import sys
from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from search.embeddings import EmbeddingService
from search.vector_store import FAISSVectorStore

load_dotenv()

def build_index(db_path: str, json_path: str, index_path: str, metadata_path: str):
    lab_records = []

    # Try loading from SQLite first
    if os.path.exists(db_path):
        print(f"Reading lab records from SQLite database: {db_path}")
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT id, name, search_text FROM labs ORDER BY id ASC")
        rows = cursor.fetchall()
        conn.close()

        for row in rows:
            lab_records.append({
                "id": row[0],
                "name": row[1],
                "search_text": row[2] or row[1]
            })

    # Fallback to JSON if SQLite empty or missing
    if not lab_records and os.path.exists(json_path):
        print(f"Reading lab records from JSON file: {json_path}")
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for idx, item in enumerate(data, start=1):
                lab_records.append({
                    "id": item.get("id", idx),
                    "name": item.get("name", ""),
                    "search_text": item.get("search_text") or item.get("name", "")
                })

    if not lab_records:
        raise ValueError(f"No lab records found in SQLite ({db_path}) or JSON ({json_path}). Please run generate_lab_knowledge.py and import_labs_to_sqlite.py first.")

    print(f"Found {len(lab_records)} lab records for FAISS embedding.")

    lab_ids = [rec["id"] for rec in lab_records]
    search_texts = [rec["search_text"] for rec in lab_records]

    # Initialize Gemini Embedding Service
    embedding_service = EmbeddingService()
    print("Generating Gemini embeddings in batch OFFLINE...")
    embeddings = embedding_service.embed_texts(search_texts, batch_size=50)

    print(f"Successfully generated {len(embeddings)} vectors.")

    # Build and save FAISS Vector Store
    vector_store = FAISSVectorStore(index_path=index_path, metadata_path=metadata_path)
    vector_store.build_index(embeddings, lab_ids)
    vector_store.save()

    print("FAISS Index build complete!")
    print(f"  FAISS Index:    {index_path}")
    print(f"  Metadata Mapping: {metadata_path}")

def main():
    parser = argparse.ArgumentParser(description="Build FAISS vector index for lab tests")
    parser.add_argument("--db", default=os.environ.get("SQLITE_DATABASE_PATH", "instance/labs.db"), help="SQLite database path")
    parser.add_argument("--json", default="data/lab_tests.json", help="JSON data file path")
    parser.add_argument("--index", default=os.environ.get("FAISS_INDEX_PATH", "indexes/labs.faiss"), help="FAISS index output path")
    parser.add_argument("--metadata", default=os.environ.get("FAISS_METADATA_PATH", "indexes/labs_metadata.json"), help="Metadata mapping output path")

    args = parser.parse_args()
    build_index(args.db, args.json, args.index, args.metadata)

if __name__ == "__main__":
    main()
