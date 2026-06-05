from __future__ import annotations

import math
from typing import Sequence

from .logging_config import get_logger
from .types import Candidate, VocabIndex

logger = get_logger(__name__)


class EmbeddingProvider:
    def embed(self, text: str) -> list[float]:
        return self.embed_query(text)

    def embed_query(self, text: str) -> list[float]:
        # TODO: Replace this with the real "query -> vector" method.
        raise NotImplementedError

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def vector_store_metadata(self) -> dict[str, object]:
        return {}


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        model_name_or_path: str = "jinaai/jina-embeddings-v5-text-nano",
        truncate_dim: int | None = None,
        use_recommended_gpu_kwargs: bool = False,
        device: str = "cpu",
        retrieval_task: str = "retrieval",
        query_prompt_name: str = "query",
        document_prompt_name: str = "document",
    ) -> None:
        from sentence_transformers import SentenceTransformer

        del use_recommended_gpu_kwargs

        self.model = SentenceTransformer(
            model_name_or_path,
            trust_remote_code=True,
            device=device,
        )
        self.model_name_or_path = model_name_or_path
        self.truncate_dim = truncate_dim
        self.retrieval_task = retrieval_task
        self.query_prompt_name = query_prompt_name
        self.document_prompt_name = document_prompt_name

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], prompt_name=self.query_prompt_name)[0]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts, prompt_name=self.document_prompt_name)

    def _encode(self, texts: Sequence[str], prompt_name: str) -> list[list[float]]:
        kwargs: dict[str, object] = {}
        if _uses_jina_v5_retrieval_model(self.model_name_or_path):
            kwargs = {
                "task": self.retrieval_task,
                "prompt_name": prompt_name,
            }

        if self.truncate_dim is not None:
            kwargs["truncate_dim"] = self.truncate_dim
        embeddings = self.model.encode(list(texts), **kwargs)
        rows = embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings
        return [row.tolist() if hasattr(row, "tolist") else list(row) for row in rows]

    def vector_store_metadata(self) -> dict[str, object]:
        encode_mode = _embedding_encode_mode(self.model_name_or_path)
        return {
            "model_name": self.model_name_or_path,
            "encode_mode": encode_mode,
            "task": self.retrieval_task if encode_mode == "jina_v5_retrieval" else None,
            "document_prompt_name": self.document_prompt_name if encode_mode == "jina_v5_retrieval" else None,
            "truncate_dim": self.truncate_dim,
        }


def _embedding_encode_mode(model_name_or_path: str) -> str:
    if _uses_jina_v5_text_matching_model(model_name_or_path):
        return "text_matching"
    if _uses_jina_v5_retrieval_model(model_name_or_path):
        return "jina_v5_retrieval"
    return "plain"


def _uses_jina_v5_text_matching_model(model_name_or_path: str) -> bool:
    normalized = model_name_or_path.replace("\\", "/").lower()
    return "jina-embeddings-v5-text-nano-text-matching" in normalized


def _uses_jina_v5_retrieval_model(model_name_or_path: str) -> bool:
    normalized = model_name_or_path.replace("\\", "/").lower()
    return "jina-embeddings-v5-text-nano" in normalized and not _uses_jina_v5_text_matching_model(model_name_or_path)


def retrieve_allowed_candidates(
    oov_word: str,
    vocab_index: VocabIndex,
    embedding_provider: EmbeddingProvider,
    top_n: int = 8,
    vector_store: object | None = None,
    query_text: str | None = None,
) -> list[Candidate]:
    query = query_text or oov_word
    if vector_store is not None:
        candidates = vector_store.search(query, embedding_provider, top_n=top_n)
        _log_candidates(oov_word, query, candidates, backend="vector_store")
        return candidates

    # Fallback path when a vector store is unavailable.
    query_vec = embedding_provider.embed_query(query)
    scored: list[Candidate] = []
    entries = list(vocab_index.entries.values())
    entry_vectors = embedding_provider.embed_documents([entry.word for entry in entries])

    for entry, entry_vec in zip(entries, entry_vectors):
        score = cosine_similarity(query_vec, entry_vec)
        scored.append(
            Candidate(
                word=entry.word,
                score=score,
                definition=entry.definition,
                source=entry.source,
                pos=entry.pos,
            )
        )

    scored.sort(key=lambda item: item.score, reverse=True)
    candidates = scored[:top_n]
    _log_candidates(oov_word, query, candidates, backend="brute_force")
    return candidates


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _log_candidates(oov_word: str, query: str, candidates: Sequence[Candidate], backend: str) -> None:
    summary = ", ".join(f"{item.word}:{item.score:.4f}" for item in candidates)
    logger.info("Retrieved candidates oov=%s query=%s backend=%s top=%d candidates=[%s]", oov_word, query, backend, len(candidates), summary)
    for item in candidates:
        logger.debug(
            "Retrieved candidate detail oov=%s query=%s word=%s score=%.6f source=%s pos=%s definition=%s",
            oov_word,
            query,
            item.word,
            item.score,
            item.source,
            item.pos,
            item.definition,
        )
