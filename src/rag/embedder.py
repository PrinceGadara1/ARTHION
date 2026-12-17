"""
src/rag/embedder.py

Lazy-loaded CPU SentenceTransformer wrapper for Step 2.4 RAG embeddings.
Applies the BGE query instruction prefix only to queries, never to documents,
and returns L2-normalised float32 vectors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from config.settings import EMBED_MODEL, HF_CACHE_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float32 array row-wise, guarding against zero-norm rows."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return (arr / norms).astype(np.float32, copy=False)


class Embedder:
    """Lazy-loading CPU embedding wrapper for settings.EMBED_MODEL."""

    def __init__(
        self,
        model_name: str = EMBED_MODEL,
        cache_dir: Path | str = HF_CACHE_DIR,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.device = device
        self._model: Any = None
        self._tokenizer: Any = None

    @property
    def model(self) -> Any:
        """Lazily load SentenceTransformer on first embedding call."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "Loading embedding model '%s' on %s (cache=%s)",
                self.model_name,
                self.device,
                self.cache_dir,
            )
            self._model = SentenceTransformer(
                self.model_name,
                cache_folder=str(self.cache_dir),
                device=self.device,
            )
            self._tokenizer = self._model.tokenizer
        return self._model

    @property
    def tokenizer(self) -> Any:
        """Return tokenizer without forcing full model weights to load if unneeded."""
        if self._tokenizer is None:
            if self._model is not None:
                self._tokenizer = self._model.tokenizer
            else:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    cache_dir=str(self.cache_dir),
                )
        return self._tokenizer

    @property
    def dim(self) -> int:
        """Return embedding dimensionality of the configured model."""
        dimension = self.model.get_sentence_embedding_dimension()
        if dimension is None:
            raise ValueError(f"Could not determine embedding dimension for '{self.model_name}'")
        return int(dimension)

    def embed_documents(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Embed document texts (no query prefix) as L2-normalised float32 rows."""
        text_list = list(texts)
        if not text_list:
            return np.empty((0, self.dim), dtype=np.float32)

        raw = self.model.encode(
            text_list,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return _l2_normalize(raw)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query with the BGE instruction prefix as a 1D float32 unit vector."""
        prefixed = f"{BGE_QUERY_INSTRUCTION}{query}"
        raw = self.model.encode(
            [prefixed],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return _l2_normalize(raw)[0]
