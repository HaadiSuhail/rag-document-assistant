from rag.processing import (
    clean_text,
    chunk_text,
    extract_text
)

from rag.embeddings import create_embeddings

import faiss
import numpy as np
import pickle

class DocumentService:

    def process_documents(self, uploaded_files):

        raw_texts = extract_text(uploaded_files)

        docs = []

        for text in raw_texts:
            docs.extend(
                chunk_text(clean_text(text))
            )

        embeddings = create_embeddings(docs)

        dim = embeddings.shape[1]

        index = faiss.IndexFlatL2(dim)

        index.add(np.array(embeddings))

        faiss.write_index(index, "faiss_index.bin")

        with open("docs.pkl", "wb") as f:
            pickle.dump(docs, f)

        return docs, index
    
    def load_existing_index(self):
        index = faiss.read_index("faiss_index.bin")

        with open("docs.pkl", "rb") as f:
            docs = pickle.load(f)

        return docs, index