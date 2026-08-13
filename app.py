import os
import json
import sys
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

# Fix Windows console UTF-8 printing
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from models.models import db
from graph import LabRAGGraph
from ocr.classify import extract_tests

load_dotenv()

app = Flask(__name__)

# Configure SQLite Database
db_path = os.environ.get("SQLITE_DATABASE_PATH", "instance/labs.db")
abs_db_path = os.path.abspath(db_path)
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{abs_db_path}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)

# Initialize Graph Runner
graph = LabRAGGraph()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/process", methods=["POST"])
def process():
    try:
        ocr_tests = []
        step_usages = []

        print("\n==================================================", flush=True)
        print("[Revvy AI OCR Layer] PIPELINE EXECUTION STARTED", flush=True)
        print("==================================================", flush=True)

        # Handle image file upload
        if "file" in request.files and request.files["file"].filename != "":
            file = request.files["file"]
            os.makedirs("temp_uploads", exist_ok=True)
            upload_path = os.path.join("temp_uploads", file.filename)
            file.save(upload_path)
            
            try:
                print(f"\n--------------------------------------------------", flush=True)
                print(f"[STEP 1: OCR EXTRACTION] Processing photo: {file.filename}", flush=True)
                print(f"--------------------------------------------------", flush=True)

                raw_results, ocr_usage = extract_tests(upload_path)
                
                print(f"  • Extracted {len(raw_results)} item(s) from handwriting", flush=True)
                if ocr_usage:
                    print(f"      Tokens: {ocr_usage.get('input_tokens')} in, {ocr_usage.get('output_tokens')} out (Total: {ocr_usage.get('total_tokens')})", flush=True)
                    print(f"      Cost:   ${ocr_usage.get('total_cost_usd'):.6f} USD (Input: ${ocr_usage.get('input_cost_usd'):.6f}, Output: ${ocr_usage.get('output_cost_usd'):.6f})", flush=True)
                    
                    step_usages.append({
                        "step": "Step 1: OCR Extraction",
                        "input_tokens": ocr_usage.get("input_tokens", 0),
                        "output_tokens": ocr_usage.get("output_tokens", 0),
                        "thinking_tokens": ocr_usage.get("thinking_tokens", 0),
                        "total_tokens": ocr_usage.get("total_tokens", 0),
                        "input_cost": ocr_usage.get("input_cost_usd", 0.0),
                        "output_cost": ocr_usage.get("output_cost_usd", 0.0),
                        "total_cost": ocr_usage.get("total_cost_usd", 0.0)
                    })

                ocr_tests = [r.get("raw_text") or r.get("test_name") for r in raw_results if (r.get("raw_text") or r.get("test_name"))]
            finally:
                if os.path.exists(upload_path):
                    os.remove(upload_path)

        elif request.is_json:
            data = request.get_json()
            ocr_tests = data.get("query", [])
            if isinstance(ocr_tests, str):
                ocr_tests = [t.strip() for t in ocr_tests.split("\n") if t.strip()]

        if not ocr_tests:
            print("[OCR] Error: No valid lab test queries detected.", flush=True)
            return jsonify({"error": "No laboratory test queries detected in document."}), 400

        print(f"\n[OCR EXTRACTED TESTS] Identified {len(ocr_tests)} raw test query string(s): {ocr_tests}", flush=True)

        # Run multi-test RAG Graph pipeline
        final_state = graph.run(ocr_tests)
        
        # Merge graph step usages
        graph_usages = final_state.get("step_usages", [])
        step_usages.extend(graph_usages)

        # Log detailed intermediate node candidate results
        print("\n--------------------------------------------------", flush=True)
        print("[STEP 3: SEARCH CANDIDATES DETAILS]", flush=True)
        print("--------------------------------------------------", flush=True)
        for idx, item in enumerate(final_state.get("search_results", []), start=1):
            print(f"\n  Query #{idx}: '{item.original_query}'", flush=True)
            print(f"    RapidFuzz Candidates:", flush=True)
            for f in item.fuzzy_results[:3]:
                print(f"      - [ID: {f.get('lab_id')}] '{f.get('name')}' (Score: {f.get('score')}%)", flush=True)
            print(f"    FAISS Candidates:", flush=True)
            for s in item.semantic_results[:3]:
                print(f"      - [ID: {s.get('lab_id')}] '{s.get('name')}' (Score: {s.get('score')})", flush=True)

        labs_list = []
        for l in final_state.get("labs", []):
            labs_list.append({
                "original_query": l.original_query,
                "lab_id": l.lab_id,
                "canonical_name": l.canonical_name,
                "confidence": l.confidence,
                "reason": l.reason
            })

        print("\n==================================================", flush=True)
        print("[FINAL MATCHED LABS RESULTS]", flush=True)
        print(json.dumps({"labs": labs_list}, indent=2, ensure_ascii=False), flush=True)

        # Print Granular Cost & Token Usage Summary across ALL Steps
        print("\n==================================================", flush=True)
        print("📊 PIPELINE COST & TOKEN USAGE BREAKDOWN BY STEP", flush=True)
        print("==================================================", flush=True)

        tot_in_tokens = 0
        tot_out_tokens = 0
        tot_in_cost = 0.0
        tot_out_cost = 0.0
        tot_pipeline_cost = 0.0

        for u in step_usages:
            step_title = u.get("step", "Step")
            in_tok = u.get("input_tokens", 0)
            out_tok = u.get("output_tokens", 0)
            tot_tok = u.get("total_tokens", 0)
            in_c = u.get("input_cost", 0.0)
            out_c = u.get("output_cost", 0.0)
            tot_c = u.get("total_cost", 0.0)

            tot_in_tokens += in_tok
            tot_out_tokens += out_tok
            tot_in_cost += in_c
            tot_out_cost += out_c
            tot_pipeline_cost += tot_c

            print(f"\n▶ {step_title}:", flush=True)
            print(f"    Input Tokens:   {in_tok:,}  (Cost: ${in_c:.6f} USD)", flush=True)
            print(f"    Output Tokens:  {out_tok:,}  (Cost: ${out_c:.6f} USD)", flush=True)
            print(f"    Step Total:     {tot_tok:,} tokens  |  Cost: ${tot_c:.6f} USD", flush=True)

        print("\n--------------------------------------------------", flush=True)
        print("💰 GRAND TOTAL PIPELINE METRICS:", flush=True)
        print(f"    Total Input Tokens:   {tot_in_tokens:,}  (Input Cost: ${tot_in_cost:.6f} USD)", flush=True)
        print(f"    Total Output Tokens:  {tot_out_tokens:,}  (Output Cost: ${tot_out_cost:.6f} USD)", flush=True)
        print(f"    Total Tokens Used:    {(tot_in_tokens + tot_out_tokens):,}", flush=True)
        print(f"    GRAND TOTAL COST:     ${tot_pipeline_cost:.6f} USD", flush=True)
        print("==================================================\n", flush=True)

        # Return clean final labs list to dashboard (No raw JSON clutter on frontend!)
        return jsonify({
            "status": "success",
            "labs": labs_list
        })

    except Exception as e:
        print(f"[APP ERROR] Exception during pipeline execution: {e}", flush=True)
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    print("\nStarting Revvy AI OCR Layer web server on http://127.0.0.1:5000", flush=True)
    app.run(host="0.0.0.0", port=5000, debug=True)
