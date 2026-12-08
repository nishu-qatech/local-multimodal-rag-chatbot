"""Configuration for the RAG Document Search Chatbot."""

import os

# Ollama settings
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

# Document settings
DOCUMENTS_DIR = os.path.join(os.path.dirname(__file__), "documents")
VECTORSTORE_DIR = os.path.join(os.path.dirname(__file__), "vectorstore")

# Chunking settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval settings
TOP_K_RESULTS = 5
# MMR (Maximal Marginal Relevance) settings for multi-document retrieval
MMR_FETCH_K = 20      # candidates pulled before diversification
MMR_LAMBDA = 0.5      # 0 = max diversity, 1 = max relevance

# Enhanced extraction: understand tables and images/diagrams inside PDFs.
# Tables are always extracted. Image OCR uses easyocr (CPU) and is slower,
# so it can be toggled here or via the OCR_ENABLED env var.
ENABLE_IMAGE_OCR = os.getenv("OCR_ENABLED", "1") not in ("0", "false", "False")
OCR_MIN_IMAGE_SIZE = 120   # skip images smaller than this (logos/icons)
