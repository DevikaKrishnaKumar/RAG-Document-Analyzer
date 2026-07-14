import re
from pypdf import PdfReader
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


def load_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:

            page_text = re.sub(
                r'\s+',
                ' ',
                page_text
            )

            text += page_text + "\n"

    return text


def split_text(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=150
    )

    return splitter.split_text(text)