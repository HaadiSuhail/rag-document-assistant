import requests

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