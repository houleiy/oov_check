from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .logging_config import get_logger
from .retriever import EmbeddingProvider
from .types import Candidate, VocabEntry, VocabIndex

logger = get_logger(__name__)

ENTRIES_FILENAME = "vocab_entries.json"
FAISS_FILENAME = "vocab.index"
METADATA_FILENAME = "metadata.json"


@dataclass
class AllowedVocabVectorStore:
    entries: list[VocabEntry]
    faiss_index: Any

    def search(self, query: str, embedding_provider: EmbeddingProvider, top_n: int = 8) -> list[Candidate]:
        query_vector = np.asarray(embedding_provider.embed_query(query), dtype="float32").reshape(1, -1)
        query_vector = _normalize_vectors(query_vector)
        limit = min(top_n, len(self.entries))

        scores, indices = self.faiss_index.search(query_vector, limit)
        logger.debug("Vector search query=%s requested_top=%d limit=%d", query, top_n, limit)
        pairs = zip(indices[0].tolist(), scores[0].tolist())

        candidates: list[Candidate] = []
        for index, score in pairs:
            if index < 0:
                continue
            entry = self.entries[index]
            candidates.append(
                Candidate(
                    word=entry.word,
                    score=float(score),
                    definition=entry.definition,
                    source=entry.source,
                    pos=entry.pos,
                )
            )
        return candidates


def build_vocab_vector_store(
    vocab_index: VocabIndex,
    embedding_provider: EmbeddingProvider,
    store_dir: str | Path,
    batch_size: int = 128,
) -> AllowedVocabVectorStore:
    store_path = Path(store_dir)
    store_path.mkdir(parents=True, exist_ok=True)

    entries = list(vocab_index.entries.values())
    words = [entry.word for entry in entries]
    logger.info("Building vector store dir=%s entries=%d batch_size=%d", store_path, len(entries), batch_size)
    vectors = _embed_in_batches(words, embedding_provider, batch_size=batch_size)
    vectors = _normalize_vectors(vectors)
    faiss_index = _build_faiss_index(vectors)

    _save_entries(store_path / ENTRIES_FILENAME, entries)
    _save_metadata(
        store_path / METADATA_FILENAME,
        len(entries),
        vectors.shape[1] if len(vectors) else 0,
        embedding_provider.vector_store_metadata(),
    )
    faiss = _import_faiss()
    faiss.write_index(faiss_index, str(store_path / FAISS_FILENAME))

    logger.info("Built vector store dir=%s entries=%d dimension=%d", store_path, len(entries), vectors.shape[1] if len(vectors) else 0)
    return AllowedVocabVectorStore(entries=entries, faiss_index=faiss_index)


def load_vocab_vector_store(store_dir: str | Path) -> AllowedVocabVectorStore:
    store_path = Path(store_dir)
    entries = _load_entries(store_path / ENTRIES_FILENAME)
    faiss_path = store_path / FAISS_FILENAME
    if not faiss_path.exists():
        raise FileNotFoundError(f"FAISS index not found: {faiss_path}")

    faiss = _import_faiss()
    faiss_index = faiss.read_index(str(faiss_path))
    logger.info("Loaded vector store dir=%s entries=%d", store_path, len(entries))
    return AllowedVocabVectorStore(entries=entries, faiss_index=faiss_index)


def load_or_build_vocab_vector_store(
    vocab_index: VocabIndex,
    embedding_provider: EmbeddingProvider,
    store_dir: str | Path,
    rebuild: bool = False,
    batch_size: int = 128,
) -> AllowedVocabVectorStore:
    store_path = Path(store_dir)
    expected_files = [store_path / ENTRIES_FILENAME, store_path / FAISS_FILENAME, store_path / METADATA_FILENAME]
    if not rebuild and all(path.exists() for path in expected_files):
        metadata = _load_metadata(store_path / METADATA_FILENAME)
        expected_metadata = _expected_metadata(embedding_provider)
        if _metadata_matches(metadata, expected_metadata):
            logger.info("Using existing vector store dir=%s", store_path)
            return load_vocab_vector_store(store_path)
        logger.info(
            "Vector store metadata mismatch; rebuilding dir=%s metadata=%s expected=%s",
            store_path,
            metadata,
            expected_metadata,
        )
    logger.info("Vector store rebuild=%s missing_or_rebuild dir=%s", rebuild, store_path)
    return build_vocab_vector_store(vocab_index, embedding_provider, store_path, batch_size=batch_size)


def _embed_in_batches(words: list[str], embedding_provider: EmbeddingProvider, batch_size: int) -> np.ndarray:
    vectors: list[list[float]] = []
    for start in range(0, len(words), batch_size):
        batch = words[start : start + batch_size]
        logger.debug("Embedding vocab batch start=%d size=%d", start, len(batch))
        vectors.extend(embedding_provider.embed_documents(batch))
    if not vectors:
        return np.zeros((0, 0), dtype="float32")
    return np.asarray(vectors, dtype="float32")


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def _build_faiss_index(vectors: np.ndarray) -> Any | None:
    faiss = _import_faiss()
    if vectors.size == 0:
        raise ValueError("Cannot build FAISS index from an empty vocabulary vector matrix.")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def _import_faiss(required: bool = True) -> Any | None:
    try:
        import faiss

        return faiss
    except ImportError:
        if required:
            raise RuntimeError("faiss is required to build/load the vocabulary vector index. Install faiss-cpu or faiss-gpu.")
        return None


def _save_entries(path: Path, entries: list[VocabEntry]) -> None:
    payload = [entry.__dict__ for entry in entries]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_entries(path: Path) -> list[VocabEntry]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [VocabEntry(**item) for item in payload]


def _save_metadata(path: Path, count: int, dimension: int, provider_metadata: dict[str, object]) -> None:
    payload = {
        "count": count,
        "dimension": dimension,
        "similarity": "cosine_via_normalized_inner_product",
        **provider_metadata,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_metadata(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _expected_metadata(embedding_provider: EmbeddingProvider) -> dict[str, object]:
    metadata = embedding_provider.vector_store_metadata()
    return {
        "model_name": metadata.get("model_name"),
        "encode_mode": metadata.get("encode_mode"),
        "task": metadata.get("task"),
        "document_prompt_name": metadata.get("document_prompt_name"),
        "truncate_dim": metadata.get("truncate_dim"),
    }


def _metadata_matches(metadata: dict[str, object], expected_metadata: dict[str, object]) -> bool:
    return all(metadata.get(key) == value for key, value in expected_metadata.items())
