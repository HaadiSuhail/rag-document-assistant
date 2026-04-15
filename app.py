# app.py

import streamlit as st
import os
import pickle
from pypdf import PdfReader
from agent import SimpleAgent

# -------------------------------
# CONFIG
# -------------------------------
st.set_page_config(page_title="AI Document Assistant", layout="wide")

st.title("📄 AI Document Assistant")
st.write("Upload documents and ask questions from them.")

# -------------------------------
# AGENT INIT
# -------------------------------
if "agent" not in st.session_state:
    st.session_state.agent = SimpleAgent()

agent = st.session_state.agent

# -------------------------------
# CHAT HISTORY
# -------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------------------
# HELPERS
# -------------------------------

def clean_text(text):
    return " ".join(text.replace("\n", " ").split())


def chunk_text(text, size=800, overlap=150):
    chunks = []
    for i in range(0, len(text), size - overlap):
        chunk = text[i:i+size]
        if len(chunk.strip()) > 50:
            chunks.append(chunk)
    return chunks


def extract_text(files):
    texts = []

    for file in files:
        if file.name.endswith(".pdf"):
            reader = PdfReader(file)
            text = ""
            for page in reader.pages:
                text += page.extract_text() or ""
            texts.append(text)

        elif file.name.endswith(".txt") or file.name.endswith(".log"):
            texts.append(file.read().decode("utf-8"))

    return texts


# -------------------------------
# LOAD INDEX
# -------------------------------
import faiss

index = None
docs = None

if os.path.exists("faiss_index.bin") and os.path.exists("docs.pkl"):
    index = faiss.read_index("faiss_index.bin")

    with open("docs.pkl", "rb") as f:
        docs = pickle.load(f)

    st.success("Loaded existing index ✅")

# -------------------------------
# FILE UPLOAD
# -------------------------------
uploaded_files = st.file_uploader(
    "Upload Documents",
    type=["pdf", "txt", "log"],
    accept_multiple_files=True
)

if uploaded_files and index is None:
    st.info("Processing documents...")

    raw_texts = extract_text(uploaded_files)

    docs = []
    for text in raw_texts:
        docs.extend(chunk_text(clean_text(text)))

    from rag import embed_model
    import numpy as np

    embeddings = embed_model.encode(docs)
    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))

    faiss.write_index(index, "faiss_index.bin")

    with open("docs.pkl", "wb") as f:
        pickle.dump(docs, f)

    st.success("Index built and saved ✅")

# -------------------------------
# CHAT
# -------------------------------
if index is not None:

    # 1️⃣ Display chat history FIRST
    for role, message in st.session_state.chat_history:
        if role == "user":
            with st.chat_message("user"):
                st.write(message)
        else:
            with st.chat_message("assistant"):
                st.write(message)

    # 2️⃣ Chat input (NOT text_input)
    user_input = st.chat_input("Ask a question")

    # 3️⃣ When user sends message
    if user_input:
        # Show user message instantly
        with st.chat_message("user"):
            st.write(user_input)

        # Generate answer
        with st.spinner("Thinking..."):
            answer, retrieved = agent.run(user_input, docs, index)

        # Show assistant response
        with st.chat_message("assistant"):
            st.write(answer)

            with st.expander("🔍 Sources"):
                for i, chunk in enumerate(retrieved, 1):
                    st.write(f"Chunk {i}:")
                    st.write(chunk[:400] + "...")
                    st.write("---")

        # 4️⃣ Save to history (VERY IMPORTANT: do this LAST)
        st.session_state.chat_history.append(("user", user_input))
        st.session_state.chat_history.append(("bot", answer))