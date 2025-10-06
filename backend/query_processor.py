from transformers import pipeline
from embeddings import load_knowledge_base, find_similar_documents, create_knowledge_base
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load model
try:
    qa_pipeline = pipeline("text2text-generation", model="google/flan-t5-base")
    logger.info("AI model loaded successfully")
except Exception as e:
    logger.error(f"Error loading AI model: {e}")
    qa_pipeline = None

# Load KB
knowledge_base = load_knowledge_base("clinical_knowledge_base.json")

def process_query(query):
    global knowledge_base

    if not qa_pipeline:
        return "<div class='error'>AI model not available. Please check backend.</div>"

    # Get KB docs
    similar_docs = find_similar_documents(query, knowledge_base, top_k=3)
    if not similar_docs:
        logger.info("No KB found, building new KB...")
        knowledge_base = create_knowledge_base(query, max_documents=3)
        similar_docs = find_similar_documents(query, knowledge_base, top_k=3)

    # Prepare snippets
    knowledge_snippets = "\n".join(
        [f"Title: {doc['title']}\nSource: {doc['source']}\nSnippet: {doc['text'][:400]}...\n"
         for doc in similar_docs]
    )

    # Build prompt
    prompt = f"""
    Case Query:
    {query}

    Relevant Knowledge Base Snippets:
    {knowledge_snippets}

    Provide:
    1. Differential diagnosis
    2. Diagnostic workup
    3. Urgent actions
    4. Treatment considerations

    Format in HTML.
    """

    try:
        result = qa_pipeline(prompt, max_length=1000, do_sample=True, temperature=0.7)
        response = result[0]['generated_text']
        return format_response(response, similar_docs)
    except Exception as e:
        logger.error(f"Error in processing: {e}")
        return f"<div class='error'>Error: {str(e)}</div>"

def format_response(response, similar_docs):
    references_html = "".join([
        f"<li><a href='{doc['url']}' target='_blank'>{doc['title']} ({doc['source']})</a></li>"
        for doc in similar_docs
    ])

    return f"""
    <div class="document-section">
        <div class="section-header">
            <span class="material-icons section-icon">clinical_notes</span>
            AI Clinical Assessment
        </div>
        <div class="section-content">{response.replace('\n', '<br>')}</div>
    </div>
    <div class="document-section">
        <div class="section-header">
            <span class="material-icons section-icon">library_books</span>
            References
        </div>
        <div class="section-content">
            <ul class="assessment-list">{references_html}</ul>
        </div>
    </div>
    """