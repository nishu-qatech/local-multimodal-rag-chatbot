"""Script to ingest documents into the vector store."""

import sys
import os

from document_loader import load_documents, load_single_document, split_documents
from vectorstore_manager import create_vectorstore, load_vectorstore, add_documents_to_vectorstore
import config


def ingest_all():
    """Ingest all documents from the documents directory."""
    print(f"Loading documents from: {config.DOCUMENTS_DIR}")
    documents = load_documents()

    if not documents:
        print("No documents found. Place files in the 'documents/' directory.")
        return

    chunks = split_documents(documents)
    create_vectorstore(chunks)
    print("Ingestion complete!")


def ingest_file(file_path: str):
    """Ingest a single file into the existing vector store."""
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    documents = load_single_document(file_path)
    if not documents:
        print("No content extracted from file.")
        return

    chunks = split_documents(documents)

    vectorstore = load_vectorstore()
    if vectorstore:
        add_documents_to_vectorstore(vectorstore, chunks)
    else:
        create_vectorstore(chunks)

    print(f"Successfully ingested: {file_path}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ingest_file(sys.argv[1])
    else:
        ingest_all()
