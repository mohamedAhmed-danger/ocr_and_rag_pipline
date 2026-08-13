import os
import sys
import json
import time
import argparse
import pandas as pd
from typing import List, Dict, Any
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Fix Windows console UTF-8 printing
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

PROMPT_TEMPLATE = """You are a medical laboratory knowledge generator.
For each laboratory test name provided below, generate high-quality knowledge fields.

Rules:
1. 'name': Preserve the exact canonical test name provided.
2. 'aliases': Generate realistic alternative names, abbreviations, common medical terminology, and naming variants. Do NOT invent unrelated tests (e.g. 'Creatinine Clearance' is NOT an alias of 'Creatinine').
3. 'description': Generate a concise, medically accurate description explaining what the test measures or assesses. Do NOT include diagnosis, treatment advice, or patient-specific recommendations.
4. 'refined_query': Create a search-oriented query containing key concepts, terminology, aliases, and abbreviations.
5. 'search_text': Create a comprehensive searchable document for vector embedding by combining: canonical name + aliases + description + key terminology + refined query.

Return a JSON array of objects, one for each test name provided:
[
  {{
    "name": "Canonical Test Name",
    "aliases": ["Alias 1", "Alias 2"],
    "description": "Concise medical description",
    "refined_query": "search query terms",
    "search_text": "Full combined text for vector embedding"
  }}
]

Input test names:
{test_names_json}
"""

def get_genai_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is missing.")
    return genai.Client(api_key=api_key)

def generate_knowledge_for_batch(client, model_name: str, test_names: List[str], max_retries: int = 2) -> List[Dict[str, Any]]:
    prompt = PROMPT_TEMPLATE.format(test_names_json=json.dumps(test_names, ensure_ascii=False))
    # Order of models to try (handling models supported by Gemini API)
    models_to_try = [model_name, "gemini-2.5-flash", "gemini-1.5-flash", "gemini-2.0-flash"]

    for model in models_to_try:
        if not model:
            continue
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                    ),
                )
                items = json.loads(response.text)
                if isinstance(items, list) and len(items) > 0:
                    return items
                elif isinstance(items, dict) and "items" in items:
                    return items["items"]
            except Exception as e:
                # Silently try next model if 404 model not found
                if "404" in str(e) or "NOT_FOUND" in str(e):
                    break
                print(f"  [Model {model} Attempt {attempt+1}/{max_retries}] API error: {e}", flush=True)
                time.sleep(1.0)

    # Baseline fallback if all models fail
    fallback_items = []
    for name in test_names:
        fallback_items.append({
            "name": name,
            "aliases": [name],
            "description": f"Laboratory test for {name}",
            "refined_query": name.lower(),
            "search_text": f"{name} Laboratory test for {name}"
        })
    return fallback_items

def process_excel_file(
    input_path: str,
    output_excel: str,
    output_json: str,
    progress_path: str,
    batch_size: int = 5,
    limit: int = None
):
    print(f"Reading lab test names from: {input_path}", flush=True)
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found at: {input_path}")

    df = pd.read_excel(input_path)
    
    candidate_cols = ['name', 'Test', 'test_name', 'Test Name', 'Service Name', 'NAME']
    name_col = None
    for col in df.columns:
        if col in candidate_cols or col.lower() == 'name' or col.lower() == 'test':
            name_col = col
            break
    if not name_col:
        name_col = df.columns[0]

    raw_names = df[name_col].dropna().astype(str).str.strip().tolist()
    names = []
    seen = set()
    for n in raw_names:
        if n and n not in seen:
            seen.add(n)
            names.append(n)

    if limit and limit > 0:
        names = names[:limit]

    print(f"Total unique lab test names to process: {len(names)}", flush=True)

    progress_map: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(progress_path):
        try:
            with open(progress_path, 'r', encoding='utf-8') as f:
                saved = json.load(f)
                for item in saved:
                    progress_map[item['name']] = item
            print(f"Loaded existing progress from {progress_path}: {len(progress_map)} items.", flush=True)
        except Exception as e:
            print(f"Could not load progress ({e}), starting fresh.", flush=True)

    to_process = [n for n in names if n not in progress_map]
    print(f"Remaining names to process: {len(to_process)}", flush=True)

    if to_process:
        client = get_genai_client()
        model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        
        for i in range(0, len(to_process), batch_size):
            batch = to_process[i:i + batch_size]
            print(f"Processing batch {i//batch_size + 1}/{(len(to_process)+batch_size-1)//batch_size}...", flush=True)
            
            items = generate_knowledge_for_batch(client, model_name, batch)
            
            for item in items:
                if isinstance(item, dict) and "name" in item:
                    progress_map[item['name']] = item

            for name in batch:
                if name not in progress_map:
                    progress_map[name] = {
                        "name": name,
                        "aliases": [name],
                        "description": f"Laboratory test for {name}",
                        "refined_query": name.lower(),
                        "search_text": f"{name} Laboratory test for {name}"
                    }

            os.makedirs(os.path.dirname(progress_path) or '.', exist_ok=True)
            with open(progress_path, 'w', encoding='utf-8') as f:
                json.dump(list(progress_map.values()), f, indent=2, ensure_ascii=False)
            
            print(f"  Saved progress. Total: {len(progress_map)}/{len(names)}", flush=True)

    final_results = []
    for idx, name in enumerate(names, start=1):
        if name in progress_map:
            item = progress_map[name]
            final_results.append({
                "id": idx,
                "name": item["name"],
                "aliases": item.get("aliases", []),
                "description": item.get("description", ""),
                "refined_query": item.get("refined_query", ""),
                "search_text": item.get("search_text", "")
            })

    os.makedirs(os.path.dirname(output_json) or '.', exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(final_results, f, indent=2, ensure_ascii=False)
    print(f"Saved generated JSON to: {output_json}", flush=True)

    os.makedirs(os.path.dirname(output_excel) or '.', exist_ok=True)
    out_df_data = []
    for r in final_results:
        out_df_data.append({
            "id": r["id"],
            "name": r["name"],
            "aliases": ", ".join(r["aliases"]),
            "description": r["description"],
            "refined_query": r["refined_query"],
            "search_text": r["search_text"]
        })
    out_df = pd.DataFrame(out_df_data)
    out_df.to_excel(output_excel, index=False)
    print(f"Saved generated Excel to: {output_excel}", flush=True)

def main():
    parser = argparse.ArgumentParser(description="Generate lab knowledge using Gemini 3.1 Flash")
    parser.add_argument("--input", default="data/lab_tests.xlsx", help="Input Excel file path")
    parser.add_argument("--output-excel", default="data/lab_tests_generated.xlsx", help="Output Excel file path")
    parser.add_argument("--output-json", default="data/lab_tests.json", help="Output JSON file path")
    parser.add_argument("--progress-file", default="data/lab_tests_progress.json", help="Progress file path")
    parser.add_argument("--batch-size", type=int, default=5, help="Batch size for API generation")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of rows processed (for testing)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input) and os.path.exists("Price_List_with_Preparation (1).xlsx"):
        args.input = "Price_List_with_Preparation (1).xlsx"

    process_excel_file(
        input_path=args.input,
        output_excel=args.output_excel,
        output_json=args.output_json,
        progress_path=args.progress_file,
        batch_size=args.batch_size,
        limit=args.limit
    )

if __name__ == "__main__":
    main()
