import requests
import json

OLLAMA_URL = "http://host.docker.internal:11434/api/generate"
MODEL = "llama3.1:8b-instruct-q4_K_M"

def build_prompt(criteria, analysis):
    return f"""You are an experienced electric guitar teacher reviewing a student's practice recording.

Exercise criteria:
- Scale: {criteria.get('scale', 'unspecified')}
- Target tempo: {criteria.get('tempo_bpm', 'unspecified')} BPM

Analysis data:
{json.dumps(analysis, indent=2)}

Write a short, encouraging but honest feedback report (150-250 words) covering:
1. Overall scale accuracy — mention the percentage and what the out-of-scale notes suggest
2. Timing consistency — mention average deviation and any noticeable drift
3. Two concrete things to practice next

Write it as if speaking directly to the student. Do not repeat raw JSON back to them."""

def generate_report(criteria, analysis):
    prompt = build_prompt(criteria, analysis)
    resp = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": prompt,
        "stream": False
    }, timeout=120)
    resp.raise_for_status()
    return resp.json()["response"]
