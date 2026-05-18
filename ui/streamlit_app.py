import streamlit as st
import os

from agents.simple_agent import SimpleAgent
from services.document_service import DocumentService

def run_app():

    st.set_page_config(page_title="AI Document Assistant", layout="wide")

    st.title("📄 AI Document Assistant")
    st.write("Upload documents and ask questions from them.")

    if "agent" not in st.session_state:
        st.session_state.agent = SimpleAgent()

    agent = st.session_state.agent

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    index = None
    docs = None

    docs_service = DocumentService()

    if os.path.exists("faiss_index.bin") and os.path.exists("docs.pkl"):
        docs, index = docs_service.load_existing_index()

        st.success("Loaded existing index ✅")

    uploaded_files = st.file_uploader(
        "Upload Documents",
        type=["pdf", "txt", "log"],
        accept_multiple_files=True
    )

    # Document service needs to go here
    if uploaded_files and index is None:

        docs, index = docs_service.process_documents(uploaded_files)

        st.success("Index built and saved ✅")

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