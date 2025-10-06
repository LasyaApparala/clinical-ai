from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
from query_processor import process_query

app = Flask(__name__, static_folder='../frontend')
CORS(app)

# Serve frontend files
@app.route('/')
def serve_index():
    return send_from_directory('../frontend', 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('../frontend', path)

@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        data = request.get_json()
        query = data.get("query", "")
        
        if not query:
            return jsonify({"error": "No query provided"}), 400
        
        # Process the query using the AI pipeline
        analysis_html = process_query(query)
        
        return jsonify({
            "query": query,
            "analysis": analysis_html
        })
        
    except Exception as e:
        return jsonify({"error": f"Processing error: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)