from utils.pdf_loader import load_pdf, split_text
from utils.embeddings import get_embeddings
from utils.vector_store import load_vector_store

from langchain_ollama import OllamaLLM

import os
import re


# -----------------------------
# Load components
# -----------------------------

print("Initializing system...")

embeddings = get_embeddings()

vector_store = load_vector_store(
    embeddings
)

llm = OllamaLLM(
    model="llama3.2:1b"
)

print("Ready!\n")


# -----------------------------
# Question answering
# -----------------------------

while True:

    question = input(
        "Ask your question (exit to quit): "
    )

    if question.strip().lower() == "exit":
        print("Closing assistant...")
        break


    # Retrieve documents
    docs = vector_store.similarity_search(
        question,
        k=5
    )


    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )


    prompt = f"""
You are a resume document analyzer.

Rules:
1. Answer only from the given context.
2. Do not say information is missing if it exists.
3. Extract exact values like phone numbers and emails.
4. Give a short direct answer.

Context:
{context}

Question:
{question}

Answer:
"""


    answer = llm.invoke(prompt)


    print("\nAnswer:")
    print(answer)
    print("\n")