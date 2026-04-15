# rag.py

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

# Load model once
embed_model = SentenceTransformer("BAAI/bge-small-en")


def retrieve(query, docs, index, k=10, final_k=3):
    query_embedding = embed_model.encode([query])
    distances, indices = index.search(query_embedding, k)

    candidates = []
    query_words = set(query.lower().split())

    for dist, i in zip(distances[0], indices[0]):
        chunk = docs[i]

        if len(chunk.strip()) < 100:
            continue

        chunk_words = set(chunk.lower().split())
        overlap = len(query_words & chunk_words)

        score = overlap - dist
        candidates.append((score, chunk))

    candidates.sort(key=lambda x: x[0], reverse=True)
    top_chunks = [chunk for _, chunk in candidates[:final_k]]

    return top_chunks


def rewrite_query(query):
    prompt = f"""
    Rewrite this question into a short, clear search query.
    Keep it concise.

    Question: {query}
    Rewritten:
    """

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen3:8b",
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1, "max_tokens": 50},
        },
    )

    return response.json()["response"].strip()


def generate_answer(context, query):
    prompt = f"""
    You are a helpful assistant.

    Answer using ONLY the context below.
    If not found, say: "I don't know based on the provided information."

    Context:
    {context}

    Question:
    {query}
    """

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen3:8b",
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2},
        },
    )

    return response.json()["response"]