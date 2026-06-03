from __future__ import annotations

import math
from typing import Sequence

from .logging_config import get_logger
from .types import Candidate, VocabIndex

logger = get_logger(__name__)


class EmbeddingProvider:
    def embed(self, text: str) -> list[float]:
        # TODO: Replace this with the real "text -> vector" method.
        raise NotImplementedError

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        model_name_or_path: str = "jinaai/jina-embeddings-v5-text-nano-text-matching",
        truncate_dim: int | None = None,
        use_recommended_gpu_kwargs: bool = True,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        model_kwargs = {}
        config_kwargs = {}
        if use_recommended_gpu_kwargs:
            import torch

            model_kwargs["dtype"] = torch.bfloat16
            config_kwargs["_attn_implementation"] = "flash_attention_2"

        self.model = SentenceTransformer(
            model_name_or_path,
            trust_remote_code=True,
            model_kwargs=model_kwargs,
            config_kwargs=config_kwargs,
        )
        self.truncate_dim = truncate_dim

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        kwargs = {}
        if self.truncate_dim is not None:
            kwargs["truncate_dim"] = self.truncate_dim
        embeddings = self.model.encode(list(texts), **kwargs)
        return embeddings.tolist()


def retrieve_allowed_candidates(
    oov_word: str,
    vocab_index: VocabIndex,
    embedding_provider: EmbeddingProvider,
    top_n: int = 8,
    vector_store: object | None = None,
) -> list[Candidate]:
    if vector_store is not None:
        candidates = vector_store.search(oov_word, embedding_provider, top_n=top_n)
        _log_candidates(oov_word, candidates, backend="vector_store")
        return candidates

    query_vec = embedding_provider.embed(oov_word)
    scored: list[Candidate] = []

    for entry in vocab_index.entries.values():
        entry_vec = embedding_provider.embed(entry.word)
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
    _log_candidates(oov_word, candidates, backend="brute_force")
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


def _log_candidates(oov_word: str, candidates: Sequence[Candidate], backend: str) -> None:
    summary = ", ".join(f"{item.word}:{item.score:.4f}" for item in candidates)
    logger.info("Retrieved candidates oov=%s backend=%s top=%d candidates=[%s]", oov_word, backend, len(candidates), summary)
    for item in candidates:
        logger.debug(
            "Retrieved candidate detail oov=%s word=%s score=%.6f source=%s pos=%s definition=%s",
            oov_word,
            item.word,
            item.score,
            item.source,
            item.pos,
            item.definition,
        )
