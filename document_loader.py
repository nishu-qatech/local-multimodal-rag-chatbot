"""Document loading and processing module."""

import os
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_core.documents import Document

import config


SUPPORTED_EXTENSIONS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".docx": UnstructuredWordDocumentLoader,
    ".doc": UnstructuredWordDocumentLoader,
}


def load_single_document(file_path: str) -> List[Document]:
    """Load a single document based on its file extension."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext not in SUPPORTED_EXTENSIONS:
        print(f"Unsupported file type: {ext} for file {file_path}")
        return []

    # PDFs go through the enhanced loader so that tables and images/diagrams
    # (not just plain text) become searchable.
    if ext == ".pdf":
        try:
            from enhanced_pdf_loader import load_pdf_enhanced

            documents = load_pdf_enhanced(file_path)
            if documents:
                return documents
            # Fall through to the basic loader if nothing was extracted.
        except Exception as e:
            print(f"Enhanced PDF load failed for {file_path}: {e}. Falling back.")

    loader_class = SUPPORTED_EXTENSIONS[ext]
    try:
        loader = loader_class(file_path)
        documents = loader.load()
        # Add source metadata
        for doc in documents:
            doc.metadata["source"] = os.path.basename(file_path)
            doc.metadata.setdefault("content_type", "text")
        return documents
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return []


def load_documents(directory: str = None) -> List[Document]:
    """Load all supported documents from the specified directory."""
    if directory is None:
        directory = config.DOCUMENTS_DIR

    if not os.path.exists(directory):
        os.makedirs(directory)
        return []

    documents = []
    for filename in os.listdir(directory):
        file_path = os.path.join(directory, filename)
        if os.path.isfile(file_path):
            docs = load_single_document(file_path)
            documents.extend(docs)

    print(f"Loaded {len(documents)} document pages from {directory}")
    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """Split documents into chunks for embedding."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks
