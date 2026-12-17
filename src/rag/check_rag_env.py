"""
src/rag/check_rag_env.py

Environment check for Step 2.4 RAG + LLM dependencies:
- Loads settings.EMBED_MODEL once, embeds 3 sample sentences, reports dim and CPU seconds.
- Reports chromadb version and whether list-valued metadata is supported in EphemeralClient.
- Reports whether GEMINI_API_KEY is set (never logs or prints the key value).
- Exits 1 if the key or embedding model is missing/unusable.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

from config.settings import EMBED_MODEL, HF_CACHE_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SAMPLE_SENTENCES = [
    "Reliance Industries posted higher quarterly refining and retail margins.",
    "TCS signed a multi-year cloud transformation contract in Europe.",
    "The RBI kept the policy repo rate unchanged amid easing inflation.",
]


def _single_line_error(exc: Exception, max_len: int = 180) -> str:
    """Collapse multi-line exception text into one concise line."""
    msg = " ".join(str(exc).split())
    if len(msg) > max_len:
        msg = msg[: max_len - 3] + "..."
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def _check_embedder(model_name: str) -> dict[str, Any]:
    """Load settings.EMBED_MODEL once and embed 3 sample sentences."""
    if not model_name or not model_name.strip():
        return {"ok": False, "error": "EMBED_MODEL is empty"}

    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, cache_folder=str(HF_CACHE_DIR))
        t0 = time.process_time()
        embeddings = model.encode(
            _SAMPLE_SENTENCES,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        cpu_seconds = time.process_time() - t0
        embed_dim = int(embeddings.shape[1]) if len(embeddings.shape) == 2 else len(embeddings[0])
        return {
            "ok": True,
            "embed_dim": embed_dim,
            "embed_cpu_seconds": round(cpu_seconds, 4),
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "embed_dim": None,
            "embed_cpu_seconds": None,
            "error": _single_line_error(exc),
        }


def _check_chromadb() -> dict[str, Any]:
    """Check chromadb version and whether list-valued metadata works in EphemeralClient."""
    try:
        import chromadb

        version = getattr(chromadb, "__version__", "unknown")
        client = chromadb.EphemeralClient()
        col_name = "rag_env_metadata_probe"
        col = client.get_or_create_collection(col_name)
        list_supported = False
        list_note = ""
        try:
            col.upsert(
                ids=["probe-1"],
                embeddings=[[0.1, 0.2, 0.3, 0.4]],
                documents=["metadata probe"],
                metadatas=[{"tickers": ["RELIANCE", "TCS"]}],
            )
            list_supported = True
        except Exception as exc:
            list_supported = False
            list_note = _single_line_error(exc)
        finally:
            try:
                client.delete_collection(col_name)
            except Exception:
                pass

        return {
            "ok": True,
            "chromadb_version": version,
            "list_metadata_supported": list_supported,
            "list_metadata_note": list_note,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "chromadb_version": "not installed",
            "list_metadata_supported": False,
            "list_metadata_note": "",
            "error": _single_line_error(exc),
        }


def collect_rag_env_info() -> dict[str, Any]:
    """Run all Step 2.4 RAG environment checks and return structured status."""
    key_set = bool(os.getenv("GEMINI_API_KEY", "").strip())
    embed_info = _check_embedder(EMBED_MODEL)
    chroma_info = _check_chromadb()

    ok = key_set and embed_info["ok"] and chroma_info["ok"]
    info = {
        "ok": ok,
        "embed_model": EMBED_MODEL,
        "hf_cache_dir": str(HF_CACHE_DIR),
        "embed_ok": embed_info["ok"],
        "embed_dim": embed_info.get("embed_dim"),
        "embed_cpu_seconds": embed_info.get("embed_cpu_seconds"),
        "embed_error": embed_info.get("error"),
        "chroma_ok": chroma_info["ok"],
        "chromadb_version": chroma_info["chromadb_version"],
        "list_metadata_supported": chroma_info["list_metadata_supported"],
        "list_metadata_note": chroma_info["list_metadata_note"],
        "chroma_error": chroma_info.get("error"),
        "gemini_api_key_status": "set" if key_set else "missing",
    }

    if embed_info["error"]:
        logger.error("EMBED_MODEL check failed (%s): %s", EMBED_MODEL, embed_info["error"])
    if chroma_info["error"]:
        logger.error("ChromaDB check failed: %s", chroma_info["error"])
    if not key_set:
        logger.warning("GEMINI_API_KEY is missing")
    logger.info(
        "RAG environment check completed (ok=%s, model=%s, dim=%s, chromadb=%s, gemini_key=%s)",
        ok,
        EMBED_MODEL,
        info["embed_dim"],
        info["chromadb_version"],
        info["gemini_api_key_status"],
    )
    return info


if __name__ == "__main__":
    info = collect_rag_env_info()
    if not info["embed_ok"]:
        print(f"ERROR: Failed to load EMBED_MODEL '{info['embed_model']}': {info['embed_error']}")
    else:
        print(f"EMBED_MODEL            : {info['embed_model']}")
        print(f"Embedding dimension    : {info['embed_dim']}")
        print(f"Embed CPU seconds (3x) : {info['embed_cpu_seconds']:.4f}s")

    if not info["chroma_ok"]:
        print(f"ERROR: ChromaDB check failed: {info['chroma_error']}")
    else:
        print(f"ChromaDB version       : {info['chromadb_version']}")
        support_str = "yes" if info["list_metadata_supported"] else "no"
        print(f"List metadata supported: {support_str}")

    print(f"GEMINI_API_KEY         : {info['gemini_api_key_status']}")

    if not info["ok"]:
        sys.exit(1)
