import os
import sys
import json
import sqlite3
import argparse
from dotenv import load_dotenv

load_dotenv()

def import_labs_to_sqlite(json_path: str, db_path: str):
    print(f"Reading lab knowledge from: {json_path}")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"JSON file not found at: {json_path}")

    with open(json_path, 'r', encoding='utf-8') as f:
        labs_data = json.load(f)

    print(f"Loaded {len(labs_data)} lab records.")

    # Ensure parent directory exists for SQLite database
    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Create table matching Flask-SQLAlchemy Labs model
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS labs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL UNIQUE,
        description TEXT,
        aliases TEXT,
        refined_query TEXT,
        search_text TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    inserted_count = 0
    updated_count = 0

    for item in labs_data:
        name = item.get("name", "").strip()
        if not name:
            continue

        description = item.get("description", "")
        aliases = item.get("aliases", [])
        aliases_json = json.dumps(aliases, ensure_ascii=False) if isinstance(aliases, list) else json.dumps([aliases], ensure_ascii=False)
        refined_query = item.get("refined_query", "")
        search_text = item.get("search_text", "")

        # Check if record already exists
        cursor.execute("SELECT id FROM labs WHERE name = ?", (name,))
        row = cursor.fetchone()

        if row:
            # Update existing record
            cursor.execute("""
            UPDATE labs
            SET description = ?, aliases = ?, refined_query = ?, search_text = ?
            WHERE name = ?
            """, (description, aliases_json, refined_query, search_text, name))
            updated_count += 1
        else:
            # Insert new record
            cursor.execute("""
            INSERT INTO labs (name, description, aliases, refined_query, search_text)
            VALUES (?, ?, ?, ?, ?)
            """, (name, description, aliases_json, refined_query, search_text))
            inserted_count += 1

    conn.commit()
    conn.close()

    print(f"SQLite Database import complete! Database path: {db_path}")
    print(f"  Inserted: {inserted_count} new lab tests.")
    print(f"  Updated:  {updated_count} existing lab tests.")

def main():
    parser = argparse.ArgumentParser(description="Import lab knowledge JSON into SQLite database")
    parser.add_argument("--json", default="data/lab_tests.json", help="Input JSON file path")
    parser.add_argument("--db", default=os.environ.get("SQLITE_DATABASE_PATH", "instance/labs.db"), help="SQLite database file path")

    args = parser.parse_args()
    import_labs_to_sqlite(args.json, args.db)

if __name__ == "__main__":
    main()
