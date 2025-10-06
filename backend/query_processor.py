from transformers import pipeline
from embeddings import load_knowledge_base, find_similar_documents, create_knowledge_base
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    qa = pipeline("text2text-generation", model="google/flan-t5-base")
    logger.info("Model loaded")
except Exception as e:
    logger.error(f"Model load failed: {e}")
    qa = None

kb = load_knowledge_base("clinical_knowledge_base.json")

def process_query(query: str) -> str:
    global kb
    if not query:
        return "<div class='error'>Empty query.</div>"

    sims = find_similar_documents(query, kb, top_k=3)
    if not sims:
        kb = create_knowledge_base(query, max_documents=3)
        sims = find_similar_documents(query, kb, top_k=3)

    snippets = "\n".join(
        [f"Title: {d['title']}\nSource: {d['source']}\nSnippet: {d['text'][:400]}...\n" for d in sims]
    )

    prompt = f"""
Case:
{query}

Context:
{snippets}

Return HTML with sections:
- Differential Diagnosis
- Diagnostic Workup
- Urgent Actions
- Treatment Considerations
"""

    if not qa:
        return _wrap_sections("""
<div class="document-section">
  <div class="section-header"><span class="material-icons section-icon">assignment</span>Differential Diagnosis</div>
  <div class="section-content"><p>Model unavailable; provide clinical details to proceed.</p></div>
</div>
""", sims)

    try:
        out = qa(prompt, max_length=1000, do_sample=True, temperature=0.7)[0]["generated_text"]
        return _wrap_sections(out, sims)
    except Exception as e:
        logger.error(f"Inference error: {e}")
        return f"<div class='error'>Error during generation: {str(e)}</div>"

def _wrap_sections(html_body: str, refs):
    refs_html = "".join(
        [f"<li><a href='{d['url']}' target='_blank'>{d['title']} ({d['source']})</a></li>" for d in refs]
    )
    return f"""
<div class="document-section">
  <h3>AI Clinical Assessment</h3>
  <div>{html_body}</div>
</div>
<div class="document-section">
  <h3>References</h3>
  <ul>{refs_html}</ul>
</div>
"""
