from utils.pdf_loader import load_pdf, split_text
from utils.embeddings import get_embeddings
from utils.vector_store import create_vector_store


PDF_PATH = "data/Sample.pdf"


print("Loading PDF...")

text = load_pdf(PDF_PATH)

print("Splitting text...")

chunks = split_text(text)

print("Total chunks:", len(chunks))


print("Loading embeddings...")

embeddings = get_embeddings()


print("Creating FAISS database...")

create_vector_store(
    chunks,
    embeddings
)


print("Database created successfully!")