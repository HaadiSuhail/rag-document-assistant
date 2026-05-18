from sentence_transformers import SentenceTransformer

# Load model once globally
embed_model = SentenceTransformer("BAAI/bge-small-en")

def create_embeddings(docs: list[str]):
    return embed_model.encode(docs)