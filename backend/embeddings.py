import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer, util
import torch
import os
import json

# Load embedding model once
embedder = SentenceTransformer('all-MiniLM-L6-v2')

def fetch_ncbi_bookshelf(query, max_results=3):
    """Fetch summaries from NCBI Bookshelf based on query"""
    base_url = "https://www.ncbi.nlm.nih.gov/books"
    search_url = f"{base_url}/?term={query}"
    response = requests.get(search_url)

    documents = []
    if response.status_code == 200:
        soup = BeautifulSoup(response.text, "html.parser")
        for link in soup.select(".rprt a")[:max_results]:
            title = link.text.strip()
            href = link['href']
            url = f"https://www.ncbi.nlm.nih.gov{href}"
            doc_text = fetch_full_text(url)
            if doc_text:
                documents.append({"title": title, "url": url, "text": doc_text, "source": "Bookshelf"})
    return documents

def fetch_pubmed_central(query, max_results=3):
    """Fetch summaries from PubMed Central"""
    base_url = "https://www.ncbi.nlm.nih.gov/pmc/"
    search_url = f"{base_url}?term={query}"
    response = requests.get(search_url)

    documents = []
    if response.status_code == 200:
        soup = BeautifulSoup(response.text, "html.parser")
        for link in soup.select(".rprt a")[:max_results]:
            title = link.text.strip()
            href = link['href']
            url = f"https://www.ncbi.nlm.nih.gov{href}"
            doc_text = fetch_full_text(url)
            if doc_text:
                documents.append({"title": title, "url": url, "text": doc_text, "source": "PubMed Central"})
    return documents

def fetch_full_text(url):
    """Extract main content from an NCBI page"""
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, "html.parser")
            content = soup.get_text()
            return " ".join(content.split()[:1000])  # Limit for efficiency
    except:
        pass
    return None

def create_knowledge_base(query, max_documents=5, save_path="clinical_knowledge_base.json"):
    """Create a knowledge base by embedding fetched documents"""
    documents = fetch_ncbi_bookshelf(query, max_documents) + fetch_pubmed_central(query, max_documents)

    if not documents:
        return []

    for doc in documents:
        doc["embedding"] = embedder.encode(doc["text"], convert_to_tensor=True).cpu().tolist()

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2)

    return documents

def load_knowledge_base(path="clinical_knowledge_base.json"):
    """Load knowledge base if available"""
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            docs = json.load(f)
            for d in docs:
                d["embedding"] = torch.tensor(d["embedding"])
            return docs
    return []

def find_similar_documents(query, knowledge_base, top_k=3):
    """Find most similar docs in KB for query"""
    if not knowledge_base:
        return []

    query_embedding = embedder.encode(query, convert_to_tensor=True)
    similarities = [
        (util.cos_sim(query_embedding, torch.tensor(doc["embedding"])).item(), doc)
        for doc in knowledge_base
    ]
    similarities.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in similarities[:top_k]]