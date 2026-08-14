import requests
import json

OLLAMA_URL = "http://host.docker.internal:11434/api/generate"
MODEL = "qwen2.5:7b"

def build_prompt(criteria, analysis):
    timing = analysis.get("timing_analysis", {})
    has_timing = "avg_deviation_ms" in timing

    timing_section = ""
    if has_timing:
        timing_section = "2. Timing consistency — mention average deviation and any noticeable drift\n"
    
    return f"""You are an experienced electric guitar teacher reviewing a student's practice recording.

Exercise criteria:
- Scale: {criteria.get('scale', 'unspecified')}

Analysis data:
{json.dumps(analysis, indent=2)}

Write a short, encouraging but honest feedback report (150-250 words) covering:
1. Overall scale accuracy — mention the percentage and what the out-of-scale notes suggest
{timing_section}{"3" if has_timing else "2"}. Two concrete things to practice next

Write it as if speaking directly to the student. Do not repeat raw JSON back to them.
{"Do not mention timing or tempo since it was not measured for this take." if not has_timing else ""}"""

def generate_report(criteria, analysis):
    prompt = build_prompt(criteria, analysis)
    resp = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": prompt,
        "stream": False
    }, timeout=120)
    resp.raise_for_status()
    return resp.json()["response"]
