from flask import Flask, request, jsonify, render_template
import os, json, tempfile
from audio_analysis import analyze
from ollama_client import generate_report

app = Flask(__name__)

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/analyze", methods=["POST"])
def analyze_route():
    if "audio" not in request.files:
        return jsonify({"error": "missing 'audio' file"}), 400

    audio_file = request.files["audio"]
    criteria_raw = request.form.get("criteria", "{}")
    try:
        criteria = json.loads(criteria_raw)
    except json.JSONDecodeError:
        return jsonify({"error": "criteria must be valid JSON"}), 400

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        analysis = analyze(tmp_path, criteria)
        report = generate_report(criteria, analysis)
    finally:
        os.remove(tmp_path)

    return jsonify({"analysis": analysis, "report": report})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)
