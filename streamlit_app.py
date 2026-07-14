import streamlit as st
import os

from utils.pdf_loader import load_pdf, split_text
from utils.embeddings import get_embeddings
from utils.vector_store import create_vector_store
from langchain_ollama import OllamaLLM


# ---------------- PAGE SETTINGS ---------------- #

st.set_page_config(
    page_title="RAG Document Analyzer",
    page_icon="📄",
    layout="wide"
)


# ---------------- CACHE ---------------- #

@st.cache_resource
def load_embeddings():
    return get_embeddings()


@st.cache_resource
def load_llm():
    return OllamaLLM(
        model="llama3.2:3b"      # use 1b if 3b is too slow
    )


# ---------------- SESSION ---------------- #

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "processed_file" not in st.session_state:
    st.session_state.processed_file = None


# ---------------- UI ---------------- #

st.title("📄 RAG Document Analyzer")

st.write(
    "Upload a PDF and ask questions about its contents."
)


uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)


# ---------------- PDF PROCESSING ---------------- #

if uploaded_file:

    # Process only if new file uploaded
    if st.session_state.processed_file != uploaded_file.name:

        os.makedirs(
            "uploads",
            exist_ok=True
        )

        upload_path = os.path.join(
            "uploads",
            uploaded_file.name
        )

        with open(upload_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.success(
            "PDF uploaded successfully!"
        )

        with st.spinner(
            "Extracting text..."
        ):

            text = load_pdf(
                upload_path
            )

            chunks = split_text(
                text
            )

        st.info(
            f"Total chunks created: {len(chunks)}"
        )

        with st.spinner(
            "Generating embeddings and creating vector database..."
        ):

            embeddings = load_embeddings()

            st.session_state.vector_store = (
                create_vector_store(
                    chunks,
                    embeddings
                )
            )

        st.session_state.processed_file = (
            uploaded_file.name
        )

        st.success(
            "Document processed successfully!"
        )


# ---------------- QUESTION ANSWERING ---------------- #

if st.session_state.vector_store:

    llm = load_llm()

    st.divider()

    question = st.text_input(
        "Ask your question"
    )

    if question:

        with st.spinner(
            "Searching document..."
        ):

            docs = (
                st.session_state.vector_store
                .similarity_search(
                    question,
                    k=8
                )
            )

        context = "\n\n".join(
            doc.page_content
            for doc in docs
        )

        prompt = f"""
You are an intelligent document assistant.

Use ONLY the provided context.

Extract exact information whenever possible.

Phone numbers, emails, names and dates may appear
with unusual symbols or formatting.
Still identify them correctly.

If the answer does not exist, reply:

Information not found in document.

Context:
{context}

Question:
{question}

Answer:
"""

        with st.spinner(
            "Generating answer..."
        ):

            answer = llm.invoke(
                prompt
            )

        st.subheader(
            "Answer"
        )

        st.success(
            answer
        )

        # Optional debugging section
        with st.expander(
            "Retrieved Context"
        ):

            for i, doc in enumerate(
                docs,
                start=1
            ):

                st.markdown(
                    f"### Chunk {i}"
                )

                st.write(
                    doc.page_content
                )

else:

    st.info(
        "Please upload a PDF first."
    )