import os
import json
import sys
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

# Fix Windows console UTF-8 printing
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from graph import LabRAGGraph
from ocr.classify import extract_tests
from models.models import db, PipelineRun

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

import uuid

@app.route("/api/process", methods=["POST"])
def process():
    run_record = PipelineRun()
    saved_image_rel_path = None

    try:
        ocr_tests = []
        step_usages = []
        raw_results = []

        print("\n==================================================", flush=True)
        print("[Revvy AI OCR Layer] PIPELINE EXECUTION STARTED", flush=True)
        print("==================================================", flush=True)

        if "file" in request.files and request.files["file"].filename != "":
            file = request.files["file"]

            # Save a permanent copy for the admin review dashboard
            history_dir = os.path.join("static", "history_uploads")
            os.makedirs(history_dir, exist_ok=True)
            ext = os.path.splitext(file.filename)[1] or ".jpg"
            unique_name = f"{uuid.uuid4().hex}{ext}"
            permanent_path = os.path.join(history_dir, unique_name)

            # Also save a temp working copy for OCR processing
            os.makedirs("temp_uploads", exist_ok=True)
            upload_path = os.path.join("temp_uploads", file.filename)
            file.save(upload_path)

            import shutil
            shutil.copy(upload_path, permanent_path)
            saved_image_rel_path = f"history_uploads/{unique_name}"

            try:
                print(f"\n--------------------------------------------------", flush=True)
                print(f"[STEP 1: OCR EXTRACTION] Processing photo: {file.filename}", flush=True)
                print(f"--------------------------------------------------", flush=True)

                raw_results, ocr_usage = extract_tests(upload_path)

                print(f"  • Extracted {len(raw_results)} item(s) from handwriting", flush=True)
                if ocr_usage:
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
            run_record.image_filename = saved_image_rel_path
            run_record.error = "No laboratory test queries detected in document."
            db.session.add(run_record)
            db.session.commit()
            print("[OCR] Error: No valid lab test queries detected.", flush=True)
            return jsonify({"error": "No laboratory test queries detected in document."}), 400

        print(f"\n[OCR EXTRACTED TESTS] Identified {len(ocr_tests)} raw test query string(s): {ocr_tests}", flush=True)

        final_state = graph.run(ocr_tests)
        graph_usages = final_state.get("step_usages", [])
        step_usages.extend(graph_usages)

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

        tot_in_tokens = sum(u.get("input_tokens", 0) for u in step_usages)
        tot_out_tokens = sum(u.get("output_tokens", 0) for u in step_usages)
        tot_pipeline_cost = sum(u.get("total_cost", 0.0) for u in step_usages)
        tot_tokens = tot_in_tokens + tot_out_tokens

        print("\n==================================================", flush=True)
        print("📊 PIPELINE COST & TOKEN USAGE BREAKDOWN BY STEP", flush=True)
        print("==================================================", flush=True)
        for u in step_usages:
            print(f"\n▶ {u.get('step','Step')}:", flush=True)
            print(f"    Input Tokens:   {u.get('input_tokens',0):,}  (Cost: ${u.get('input_cost',0.0):.6f} USD)", flush=True)
            print(f"    Output Tokens:  {u.get('output_tokens',0):,}  (Cost: ${u.get('output_cost',0.0):.6f} USD)", flush=True)
            print(f"    Step Total:     {u.get('total_tokens',0):,} tokens  |  Cost: ${u.get('total_cost',0.0):.6f} USD", flush=True)

        print("\n--------------------------------------------------", flush=True)
        print("💰 GRAND TOTAL PIPELINE METRICS:", flush=True)
        print(f"    GRAND TOTAL COST:     ${tot_pipeline_cost:.6f} USD", flush=True)
        print("==================================================\n", flush=True)

        # Save this run to the database for the admin review dashboard
        run_record.image_filename = saved_image_rel_path
        run_record.ocr_raw = json.dumps(raw_results, ensure_ascii=False)
        run_record.labs_result = json.dumps(labs_list, ensure_ascii=False)
        run_record.total_tokens = tot_tokens
        run_record.total_cost_usd = round(tot_pipeline_cost, 6)
        db.session.add(run_record)
        db.session.commit()

        return jsonify({
            "status": "success",
            "labs": labs_list
        })

    except Exception as e:
        print(f"[APP ERROR] Exception during pipeline execution: {e}", flush=True)
        try:
            run_record.image_filename = saved_image_rel_path
            run_record.error = str(e)
            db.session.add(run_record)
            db.session.commit()
        except Exception:
            pass
        return jsonify({"error": str(e)}), 500
@app.route("/revvy-internal")
def admin_dashboard():
    runs = PipelineRun.query.order_by(PipelineRun.created_at.desc()).all()
    return render_template("admin_dashboard.html", runs=[r.to_dict() for r in runs])    

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    print("\nStarting Revvy AI OCR Layer web server on http://127.0.0.1:5000", flush=True)
    app.run(host="0.0.0.0", port=5000, debug=True)
