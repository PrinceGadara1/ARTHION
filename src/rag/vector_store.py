"""
src/rag/vector_store.py

ChromaDB vector store wrapper for Step 2.4 news chunks.
Uses PersistentClient(settings.CHROMA_DIR) by default (tests pass EphemeralClient),
cosine HNSW distance, and refuses to open a collection built with a different
embedding model unless rebuilt explicitly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import chromadb
import numpy as np

from config.settings import CHROMA_COLLECTION, CHROMA_DIR, EMBED_MODEL
from src.utils.logger import get_logger

logger = get_logger(__name__)


class NewsVectorStore:
    """ChromaDB wrapper enforcing cosine distance and embed_model consistency."""

    def __init__(
        self,
        client: Any | None = None,
        collection_name: str = CHROMA_COLLECTION,
        embed_model: str = EMBED_MODEL,
        dim: int | None = None,
        chroma_dir: Path | str = CHROMA_DIR,
        rebuild: bool = False,
    ) -> None:
        self.collection_name = collection_name
        self.embed_model = embed_model
        self._dim = int(dim) if dim is not None else None

        if client is None:
            persist_path = Path(chroma_dir)
            persist_path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_path))
        else:
            self._client = client

        self._collection: Any | None = None
        if rebuild:
            self._delete_if_exists()
            if self._dim is not None:
                self._collection = self._create_collection(self._dim)
        else:
            self._open_existing_or_prepare()

    def _delete_if_exists(self) -> None:
        existing_names = {c.name for c in self._client.list_collections()}
        if self.collection_name in existing_names:
            self._client.delete_collection(self.collection_name)
            logger.info("Deleted existing Chroma collection '%s' for rebuild", self.collection_name)

    def _create_collection(self, dim: int) -> Any:
        meta = {
            "hnsw:space": "cosine",
            "embed_model": self.embed_model,
            "dim": int(dim),
        }
        col = self._client.create_collection(name=self.collection_name, metadata=meta)
        self._dim = int(dim)
        logger.info(
            "Created Chroma collection '%s' (embed_model=%s, dim=%d, space=cosine)",
            self.collection_name,
            self.embed_model,
            self._dim,
        )
        return col

    def _open_existing_or_prepare(self) -> None:
        existing_names = {c.name for c in self._client.list_collections()}
        if self.collection_name not in existing_names:
            if self._dim is not None:
                self._collection = self._create_collection(self._dim)
            return

        col = self._client.get_collection(self.collection_name)
        meta = col.metadata or {}
        stored_model = meta.get("embed_model")
        stored_dim = meta.get("dim")

        if stored_model != self.embed_model:
            raise ValueError(
                f"Chroma collection '{self.collection_name}' was built with "
                f"embed_model={stored_model!r}, which differs from configured "
                f"EMBED_MODEL={self.embed_model!r}. Re-run with --rebuild to recreate it."
            )

        if self._dim is not None and stored_dim is not None and int(stored_dim) != self._dim:
            raise ValueError(
                f"Chroma collection '{self.collection_name}' has dim={stored_dim}, "
                f"expected dim={self._dim}. Re-run with --rebuild to recreate it."
            )

        if stored_dim is not None:
            self._dim = int(stored_dim)
        self._collection = col

    @property
    def collection(self) -> Any | None:
        """Return underlying Chroma collection (None only if empty and dim not yet known)."""
        return self._collection

    @property
    def dim(self) -> int | None:
        """Return stored embedding dimension if known."""
        return self._dim

    def upsert_chunks(
        self,
        records: Sequence[dict[str, Any]],
        embeddings: np.ndarray | Sequence[Sequence[float]],
    ) -> int:
        """Upsert chunk records and their matching embeddings into Chroma."""
        rec_list = list(records)
        if not rec_list:
            return 0

        emb_arr = np.asarray(embeddings, dtype=np.float32)
        if emb_arr.ndim != 2 or emb_arr.shape[0] != len(rec_list):
            raise ValueError(
                f"Expected embeddings shape ({len(rec_list)}, dim), got {emb_arr.shape}"
            )
        emb_dim = int(emb_arr.shape[1])

        if self._collection is None:
            self._collection = self._create_collection(emb_dim)
        elif self._dim is not None and emb_dim != self._dim:
            raise ValueError(
                f"Embedding dim {emb_dim} does not match collection dim {self._dim}. "
                f"Re-run with --rebuild to recreate it."
            )

        self._collection.upsert(
            ids=[str(r["id"]) for r in rec_list],
            embeddings=emb_arr.tolist(),
            documents=[str(r["document"]) for r in rec_list],
            metadatas=[dict(r["metadata"]) for r in rec_list],
        )
        return len(rec_list)

    def count(self) -> int:
        """Return number of chunks stored in the collection."""
        if self._collection is None:
            return 0
        return int(self._collection.count())

    def get(
        self,
        ids: Sequence[str],
        include: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Fetch records by ID (returns empty structure for empty IDs or uncreated index)."""
        id_list = [str(i) for i in ids]
        if self._collection is None or not id_list:
            return {"ids": [], "documents": [], "metadatas": []}
        return self._collection.get(
            ids=id_list,
            include=list(include) if include is not None else ["documents", "metadatas"],
        )

    def query(
        self,
        embedding: Sequence[float] | np.ndarray,
        n: int = 10,
        where: dict[str, Any] | None = None,
        include: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Query top-n nearest chunks using cosine distance and optional metadata filter."""
        inc = list(include) if include is not None else ["documents", "metadatas", "distances"]
        total = self.count()
        if self._collection is None or total == 0 or n <= 0:
            empty: dict[str, Any] = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
            if "embeddings" in inc:
                empty["embeddings"] = [[]]
            return empty

        n_results = min(int(n), total)
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if self._dim is not None and vec.shape[0] != self._dim:
            raise ValueError(
                f"Query embedding dim {vec.shape[0]} does not match collection dim {self._dim}"
            )

        kwargs: dict[str, Any] = {
            "query_embeddings": [vec.tolist()],
            "n_results": n_results,
            "include": inc,
        }
        if where is not None:
            kwargs["where"] = where
        return self._collection.query(**kwargs)
