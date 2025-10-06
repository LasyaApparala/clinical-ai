from flask import Flask, request, jsonify
from query_processor import process_query

app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health():
    return {"status": "ok"}, 200

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    analysis_html = process_query(query)
    return jsonify({"query": query, "analysis": analysis_html})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
