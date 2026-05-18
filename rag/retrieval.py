from rag.embeddings import create_embeddings

def retrieve(
    query: str,
    docs: list[str],
    index,
    k: int = 10,
    final_k: int = 3
) -> list[str]:
    query_embedding = create_embeddings([query])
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