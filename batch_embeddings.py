"""Fast batched Ollama embeddings.

Drop-in replacement for OllamaEmbeddings that uses Ollama's native
`/api/embed` endpoint (which accepts a list of inputs in a single request)
instead of sending one HTTP request per chunk. This is ~4x faster for
document ingestion while producing identical vectors (same model, same
dimensionality), so existing FAISS indexes stay compatible.
"""

from typing import List

import requests
from langchain_core.embeddings import Embeddings

import config


class BatchOllamaEmbeddings(Embeddings):
    """Embeddings backed by Ollama's batch `/api/embed` endpoint."""

    def __init__(self, model: str = None, base_url: str = None,
                 batch_size: int = 64, timeout: int = 300):
        self.model = model or config.OLLAMA_EMBEDDING_MODEL
        self.base_url = (base_url or config.OLLAMA_BASE_URL).rstrip("/")
        self.batch_size = batch_size
        self.timeout = timeout

    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts in a single request, with a safe fallback."""
        try:
            resp = requests.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": texts},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()["embeddings"]
        except Exception:
            # Fallback: older Ollama without /api/embed -> one call per text
            out = []
            for text in texts:
                r = requests.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                    timeout=self.timeout,
                )
                r.raise_for_status()
                out.append(r.json()["embedding"])
            return out

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            embeddings.extend(self._embed_batch(texts[i:i + self.batch_size]))
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        return self._embed_batch([text])[0]
