import os
import json
import sqlite3
from typing import List, Dict, Any, Optional
from rapidfuzz import process, fuzz
from dotenv import load_dotenv

load_dotenv()

class FuzzySearch:
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or os.environ.get("SQLITE_DATABASE_PATH", "instance/labs.db")
        self.lab_targets: List[Dict[str, Any]] = []
        self._load_targets()

    def _load_targets(self):
        """Load lab records from SQLite database and build search target index."""
        if not os.path.exists(self.db_path):
            print(f"Warning: SQLite DB not found at {self.db_path} for FuzzySearch.")
            return

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT id, name, aliases FROM labs")
        rows = cursor.fetchall()
        conn.close()

        self.lab_targets = []
        for row in rows:
            lab_id, canonical_name, aliases_str = row[0], row[1], row[2]
            aliases = []
            if aliases_str:
                try:
                    aliases = json.loads(aliases_str)
                except Exception:
                    aliases = [aliases_str]

            # Store canonical name target
            self.lab_targets.append({
                "target_text": canonical_name,
                "lab_id": lab_id,
                "canonical_name": canonical_name,
                "is_alias": False
            })

            # Store alias targets
            for alias in aliases:
                if alias and alias.strip().lower() != canonical_name.strip().lower():
                    self.lab_targets.append({
                        "target_text": alias.strip(),
                        "lab_id": lab_id,
                        "canonical_name": canonical_name,
                        "is_alias": True
                    })

        print(f"FuzzySearch loaded {len(self.lab_targets)} search target strings across all labs.")

    def search(self, original_query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Perform fuzzy search on original OCR query text against names and aliases.
        Returns top K matched candidates sorted by fuzzy score.
        """
        if not original_query or not original_query.strip() or not self.lab_targets:
            return []

        top_k = top_k or int(os.environ.get("FUZZY_TOP_K", 10))
        target_strings = [t["target_text"] for t in self.lab_targets]

        # Use RapidFuzz process.extract with WRatio scorer
        matches = process.extract(
            query=original_query.strip(),
            choices=target_strings,
            scorer=fuzz.WRatio,
            limit=top_k * 3
        )

        # Deduplicate matches by lab_id, keeping the highest score for each lab
        best_lab_matches: Dict[int, Dict[str, Any]] = {}

        for matched_str, score, idx in matches:
            target_info = self.lab_targets[idx]
            lab_id = target_info["lab_id"]

            if lab_id not in best_lab_matches or score > best_lab_matches[lab_id]["score"]:
                best_lab_matches[lab_id] = {
                    "lab_id": lab_id,
                    "name": target_info["canonical_name"],
                    "matched_term": matched_str,
                    "score": round(float(score), 2),
                    "source": "fuzzy"
                }

        # Sort deduplicated results by score descending
        sorted_results = sorted(best_lab_matches.values(), key=lambda x: x["score"], reverse=True)
        return sorted_results[:top_k]
