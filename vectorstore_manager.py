"""Vector store management module using FAISS."""

import os
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

import config
from batch_embeddings import BatchOllamaEmbeddings


def get_embeddings():
    """Get the embedding model instance (fast batched Ollama embeddings)."""
    return BatchOllamaEmbeddings(
        model=config.OLLAMA_EMBEDDING_MODEL,
        base_url=config.OLLAMA_BASE_URL,
    )


def create_vectorstore(documents: List[Document]) -> FAISS:
    """Create a new FAISS vector store from documents."""
    if not documents:
        raise ValueError("No documents provided to create vector store.")

    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(documents, embeddings)

    # Save to disk
    vectorstore.save_local(config.VECTORSTORE_DIR)
    print(f"Vector store created and saved to {config.VECTORSTORE_DIR}")
    return vectorstore


def load_vectorstore() -> Optional[FAISS]:
    """Load an existing FAISS vector store from disk."""
    index_path = os.path.join(config.VECTORSTORE_DIR, "index.faiss")
    if not os.path.exists(index_path):
        return None

    embeddings = get_embeddings()
    vectorstore = FAISS.load_local(
        config.VECTORSTORE_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print("Vector store loaded from disk.")
    return vectorstore


def add_documents_to_vectorstore(
    vectorstore: FAISS, documents: List[Document]
) -> FAISS:
    """Add new documents to an existing vector store."""
    if not documents:
        return vectorstore

    vectorstore.add_documents(documents)
    vectorstore.save_local(config.VECTORSTORE_DIR)
    print(f"Added {len(documents)} chunks to vector store.")
    return vectorstore
