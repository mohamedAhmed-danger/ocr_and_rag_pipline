"""
Handwritten lab test name OCR using Gemini 3.6 Flash.

Setup:
    pip install google-genai
    export GEMINI_API_KEY="your-key-here"

Usage:
    python lab_test_ocr.py path/to/photo.jpg
"""

import os
import sys
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from utils.pricing import calc_usage
from ocr.image_preprocessing import preprocess_image
load_dotenv()  # reads GEMINI_API_KEY (and anything else) from a local .env file

# ---- Config ----
MODEL = "gemini-3.6-flash"   # use the full model, not flash-lite, for handwriting
THINKING_LEVEL = "minimal"   # named constant for reasoning depth

PROMPT = """This is a photo of a handwritten laboratory test order.

Extract EVERY DISTINCT laboratory test written in the image.

IMPORTANT SEGMENTATION RULES:
- Return ONE object for EACH distinct laboratory test.
- If multiple distinct laboratory tests are written on the SAME LINE, split them into separate objects.
- The physical line on the paper does NOT define the test boundary.
- Do NOT merge multiple distinct tests just because they appear on the same line.
- Preserve the original wording in "raw_text".
- Do NOT expand abbreviations in "raw_text".
- Do NOT normalize or replace the original text in "raw_text".
- "test_name" may contain your best interpretation of the test, but do not invent a test that is not supported by the handwriting.
- If a group of words clearly represents ONE named laboratory test or panel, keep it as ONE object.
- Do not split a multi-word test name into separate tests.
- Do not split a named ratio or combined test when it is clearly one laboratory test.
- If two tests are separated by commas, "&", "and", "/", or spaces, use medical context to determine whether they are separate tests. These separators do NOT automatically mean that they are separate tests.
- If you see two clearly distinct tests such as "Urea, Creat", return TWO objects.
- If you see "CBC, Differential" and it clearly refers to a single named CBC differential test/panel, keep it as ONE object.
- Never add a test merely because it is commonly ordered together with another test.

TRANSCRIPTION RULES:
- Transcribe exactly what is actually written.
- Do not "correct" ambiguous handwriting in raw_text.
- If a word is unclear, give your best transcription of the visible characters in raw_text.
- Set confidence to "low" when the handwriting is ambiguous.
- Put your best interpretation in test_name.
- Leave test_name empty if there is no reasonable interpretation.

COMMON ABBREVIATIONS:
CBC, LFT, KFT, TSH, HbA1c, RBS, FBS, Lipid Profile,
Urine R/E, ESR, CRP.

These are only examples of possible abbreviations.
Do NOT force a match to one of them if it is not actually written.

IMPORTANT EXAMPLES:

Input text:
"Urea, Creat"

Output:
[
  {
    "test_name": "Urea",
    "raw_text": "Urea",
    "confidence": "high"
  },
  {
    "test_name": "Creatinine",
    "raw_text": "Creat",
    "confidence": "high"
  }
]

Input text:
"Urea and Creatinine"

Output:
[
  {
    "test_name": "Urea",
    "raw_text": "Urea",
    "confidence": "high"
  },
  {
    "test_name": "Creatinine",
    "raw_text": "Creatinine",
    "confidence": "high"
  }
]

Input text:
"CBC"

Output:
[
  {
    "test_name": "CBC",
    "raw_text": "CBC",
    "confidence": "high"
  }
]

Input text:
"CBC, Differential"

If this clearly refers to one named test/panel, return ONE object.

Input text:
"Lipid Profile"

Output ONE object.

Input text:
"Urea / Creatinine Ratio"

Output ONE object because this is a single named ratio test.

Return ONLY the structured JSON array.
"""

# JSON schema for structured output (Gemini's schema format - single type per field,
# not JSON Schema unions like ["string", "null"])
RESPONSE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "test_name": {
                "type": "string",
                "description": "Best interpretation of the laboratory test represented by the handwriting. Do not invent a test. Keep empty if there is no reasonable interpretation.",

            },
            "raw_text": {
                "type": "string",
                "description": "Literal transcription of what's written, unedited",
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
            },
        },
        "required": ["raw_text", "confidence", "test_name"],
    },
}

# Reference list for post-hoc validation -- replace with your lab's real list.
# Include BOTH the abbreviation and common full-name variants, since the model
# may return either depending on what's legible in the handwriting.
KNOWN_TESTS = [
    "CBC", "Complete Blood Count",
    "LFT", "Liver Function Test",
    "KFT", "Kidney Function Test",
    "TSH",
    "HbA1c",
    "RBS", "Random Blood Sugar",
    "FBS", "Fasting Blood Sugar",
    "Lipid Profile",
    "Urine R/E", "Urine Routine Examination", "Midstream Urine Analysis",
    "ESR",
    "CRP",
    "Vitamin D",
    "Vitamin B12",
    "Serum Creatinine",
    "Blood Urea",
    "Widal",
    "ABO Rh", "ABO Blood Grouping and Rh Factor",
    "Prothrombin Time", "PT", "INR", "PTT",
    "Toxoplasma IgM", "Toxoplasma IgG",
    "Lupus Anticoagulant",
]


def closest_match(name, known_list, max_distance=2):
    """Simple fuzzy match; swap for rapidfuzz/thefuzz for real use."""
    if not name:
        return None
    name_lower = name.lower()
    best, best_dist = None, max_distance + 1
    for candidate in known_list:
        dist = _levenshtein(name_lower, candidate.lower())
        if dist < best_dist:
            best, best_dist = candidate, dist
    return best if best_dist <= max_distance else None


def _levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def extract_tests(image_path: str):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    cleaned_path = preprocess_image(image_path)

    with open(cleaned_path, "rb") as f:
        image_bytes = f.read()

    ext = cleaned_path.lower().split(".")[-1]
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime),
            PROMPT,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
            thinking_config=types.ThinkingConfig(
                thinking_level=THINKING_LEVEL
            ),
        ),
    )

    results = json.loads(response.text)

    # Post-process: flag anything that doesn't match a known test
    for item in results:
        matched = closest_match(item.get("test_name"), KNOWN_TESTS)
        item["matched_known_test"] = matched
        item["needs_review"] = (
            item["confidence"] != "high" or matched is None
        )

    usage = calc_usage(response, "Step 1: OCR Extraction", MODEL)
    # Map dictionary keys for backward compatibility
    usage["input_cost_usd"] = usage["input_cost"]
    usage["output_cost_usd"] = usage["output_cost"]
    usage["total_cost_usd"] = usage["total_cost"]
    return results, usage


def extract_ocr_test_strings(image_path: str):
    """Extract list of raw OCR lab test strings from an image for the graph pipeline."""
    results, _ = extract_tests(image_path)
    ocr_queries = []
    for item in results:
        raw = item.get("raw_text") or item.get("test_name")
        if raw and raw.strip():
            ocr_queries.append(raw.strip())
    return ocr_queries




if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python lab_test_ocr.py <image_path>")
        sys.exit(1)

    results, usage = extract_tests(sys.argv[1])
    print(json.dumps(results, indent=2))

    flagged = [r for r in results if r["needs_review"]]
    if flagged:
        print(f"\n{len(flagged)} item(s) need human review:")
        for r in flagged:
            print(f"  - raw: {r['raw_text']!r} -> guess: {r['test_name']!r}")

    print("\n--- Usage & cost ---")
    print(f"Input tokens:    {usage['input_tokens']}")
    print(f"Output tokens:   {usage['output_tokens']}"
          + (f" (+{usage['thinking_tokens']} thinking)" if usage["thinking_tokens"] else ""))
    print(f"Total tokens:    {usage['total_tokens']}")
    print(f"Input cost:      ${usage['input_cost_usd']:.6f}")
    print(f"Output cost:     ${usage['output_cost_usd']:.6f}")
    print(f"Total cost:      ${usage['total_cost_usd']:.6f}")