from __future__ import annotations

import inspect
import time
from typing import Literal, Sequence

from .api_oov_detector import OutOfWordApiClient, detect_oov_words_via_api
from .lemmatizer import Lemmatizer
from .logging_config import get_logger
from .oov_detector import TOKEN_RE, _guess_pos, _normalize_token, _sentence_for_position, _sentence_spans, detect_oov_words
from .retriever import EmbeddingProvider, retrieve_allowed_candidates
from .text_normalizer import normalize_input_text
from .types import Candidate, LLMRewriter, OOVHit, OptimizeResult, OptimizeRound, VocabIndex

OOVDetectorMode = Literal["api", "local"]
logger = get_logger(__name__)


def optimize_to_junior_vocab(
    task_prompt: str,
    draft_text: str,
    vocab_index: VocabIndex,
    embedding_provider: EmbeddingProvider,
    llm_rewriter: LLMRewriter,
    max_rounds: int = 3,
    oov_ratio_threshold: float = 0.05,
    top_n: int = 8,
    retry_top_n_increment: int = 10,
    retry_temperature_increment: float = 0.2,
    max_temperature: float = 1.0,
    vector_store: object | None = None,
    vocab_level: str | int = "junior",
    oov_detector_mode: OOVDetectorMode = "api",
    api_client: OutOfWordApiClient | None = None,
    context: str = "",
    provided_oov_words: Sequence[str] | None = None,
) -> OptimizeResult:
    draft_text = normalize_input_text(draft_text)
    current_text = draft_text
    rounds: list[OptimizeRound] = []
    round_top_n = top_n
    round_temperature = _initial_temperature(llm_rewriter)
    lemmatizer = Lemmatizer()
    effective_api_client = api_client or OutOfWordApiClient()
    cached_text: str | None = None
    cached_oov_hits: list[OOVHit] | None = None
    candidate_cache: dict[tuple[str, str, int], tuple[Candidate, ...]] = {}
    original_word_count = _count_words(draft_text)
    initial_oov_hits = _build_provided_oov_hits(draft_text, provided_oov_words or (), lemmatizer)
    if oov_ratio_threshold < 0:
        raise ValueError("oov_ratio_threshold must be greater than or equal to 0.")
    if retry_top_n_increment < 0:
        raise ValueError("retry_top_n_increment must be greater than or equal to 0.")
    if retry_temperature_increment < 0:
        raise ValueError("retry_temperature_increment must be greater than or equal to 0.")
    if max_temperature < 0:
        raise ValueError("max_temperature must be greater than or equal to 0.")
    logger.info(
        "Starting optimization vocab_level=%s detector=%s max_rounds=%d oov_ratio_threshold=%.4f top_n=%d retry_top_n_increment=%d temperature=%.2f retry_temperature_increment=%.2f max_temperature=%.2f text_chars=%d original_words=%d provided_oov=%d",
        vocab_level,
        oov_detector_mode,
        max_rounds,
        oov_ratio_threshold,
        top_n,
        retry_top_n_increment,
        round_temperature,
        retry_temperature_increment,
        max_temperature,
        len(draft_text),
        original_word_count,
        len(initial_oov_hits),
    )

    for round_index in range(1, max_rounds + 1):
        using_provided_oov = round_index == 1 and bool(initial_oov_hits)
        if using_provided_oov:
            oov_hits = initial_oov_hits
            logger.info("Round %d using provided OOV words=%s", round_index, [hit.normalized for hit in oov_hits])
        else:
            logger.info("Round %d detecting OOV words", round_index)
            oov_hits = _detect_oov_words(
                current_text,
                vocab_index,
                vocab_level=vocab_level,
                mode=oov_detector_mode,
                api_client=effective_api_client,
                context=context,
                lemmatizer=lemmatizer,
                cached_text=cached_text,
                cached_oov_hits=cached_oov_hits,
            )
            cached_text = current_text
            cached_oov_hits = oov_hits
        current_oov_ratio = _oov_ratio(len(oov_hits), original_word_count)
        logger.info(
            "Round %d OOV hits=%d ratio=%.4f threshold=%.4f words=%s",
            round_index,
            len(oov_hits),
            current_oov_ratio,
            oov_ratio_threshold,
            [hit.normalized for hit in oov_hits],
        )
        if _is_oov_compliant(len(oov_hits), original_word_count, oov_ratio_threshold):
            stopped_reason = "no_oov_words" if not oov_hits else "oov_ratio_within_threshold"
            logger.info("Optimization stopped reason=%s rounds=%d", stopped_reason, len(rounds))
            return OptimizeResult(
                final_text=current_text,
                is_compliant=True,
                rounds=tuple(rounds),
                remaining_oov_hits=tuple(oov_hits),
                stopped_reason=stopped_reason,
            )

        candidates_by_word: dict[str, tuple[Candidate, ...]] = {}
        for hit in oov_hits:
            if hit.normalized not in candidates_by_word:
                logger.info("Round %d retrieving candidates for oov=%s top_n=%d", round_index, hit.normalized, round_top_n)
                query_text = _candidate_query_text(hit, embedding_provider)
                cache_key = (hit.normalized, query_text, round_top_n)
                if cache_key not in candidate_cache:
                    retrieve_started = time.perf_counter()
                    candidate_cache[cache_key] = tuple(
                        retrieve_allowed_candidates(
                            hit.normalized,
                            vocab_index,
                            embedding_provider,
                            top_n=round_top_n,
                            vector_store=vector_store,
                            query_text=query_text,
                        )
                    )
                    logger.info(
                        "Round %d retrieved candidates for oov=%s elapsed_ms=%.1f",
                        round_index,
                        hit.normalized,
                        _elapsed_ms(retrieve_started),
                    )
                candidates_by_word[hit.normalized] = candidate_cache[cache_key]

        logger.info("Round %d rewriting text temperature=%.2f", round_index, round_temperature)
        rewrite_started = time.perf_counter()
        rewritten = _rewrite_text(llm_rewriter, task_prompt, current_text, oov_hits, candidates_by_word, round_temperature)
        logger.info(
            "Round %d rewrite complete input_chars=%d output_chars=%d elapsed_ms=%.1f",
            round_index,
            len(current_text),
            len(rewritten),
            _elapsed_ms(rewrite_started),
        )
        rounds.append(
            OptimizeRound(
                round_index=round_index,
                input_text=current_text,
                output_text=rewritten,
                oov_hits=tuple(oov_hits),
                candidates_by_word=candidates_by_word,
            )
        )

        if rewritten.strip() == current_text.strip():
            round_top_n, round_temperature = _increase_retry_parameters(
                round_top_n,
                round_temperature,
                retry_top_n_increment,
                retry_temperature_increment,
                max_temperature,
            )
            logger.info(
                "Round %d no text change; retrying with top_n=%d temperature=%.2f if rounds remain",
                round_index,
                round_top_n,
                round_temperature,
            )
            continue

        next_hits = _detect_oov_words(
            rewritten,
            vocab_index,
            vocab_level=vocab_level,
            mode=oov_detector_mode,
            api_client=effective_api_client,
            context=context,
            lemmatizer=lemmatizer,
        )
        cached_text = rewritten
        cached_oov_hits = next_hits
        next_oov_ratio = _oov_ratio(len(next_hits), original_word_count)
        logger.info(
            "Round %d post-rewrite OOV hits=%d ratio=%.4f threshold=%.4f words=%s",
            round_index,
            len(next_hits),
            next_oov_ratio,
            oov_ratio_threshold,
            [hit.normalized for hit in next_hits],
        )
        if _is_oov_compliant(len(next_hits), original_word_count, oov_ratio_threshold):
            stopped_reason = "no_oov_words" if not next_hits else "oov_ratio_within_threshold"
            logger.info("Optimization stopped reason=%s round=%d", stopped_reason, round_index)
            return OptimizeResult(
                final_text=rewritten,
                is_compliant=True,
                rounds=tuple(rounds),
                remaining_oov_hits=tuple(next_hits),
                stopped_reason=stopped_reason,
            )
        if len(next_hits) >= len(oov_hits):
            round_top_n, round_temperature = _increase_retry_parameters(
                round_top_n,
                round_temperature,
                retry_top_n_increment,
                retry_temperature_increment,
                max_temperature,
            )
            logger.info(
                "Round %d rewrite did not reduce OOV count; keeping previous text and retrying with top_n=%d temperature=%.2f if rounds remain current_oov_count=%d next_oov_count=%d",
                round_index,
                round_top_n,
                round_temperature,
                len(oov_hits),
                len(next_hits),
            )
            cached_text = current_text
            cached_oov_hits = oov_hits
            continue

        current_text = rewritten

    remaining = _detect_oov_words(
        current_text,
        vocab_index,
        vocab_level=vocab_level,
        mode=oov_detector_mode,
        api_client=effective_api_client,
        context=context,
        lemmatizer=lemmatizer,
        cached_text=cached_text,
        cached_oov_hits=cached_oov_hits,
    )
    is_compliant = _is_oov_compliant(len(remaining), original_word_count, oov_ratio_threshold)
    stopped_reason = (
        "no_oov_words"
        if not remaining
        else "oov_ratio_within_threshold"
        if is_compliant
        else "max_rounds_reached"
    )
    logger.info(
        "Optimization stopped reason=%s remaining_oov=%d ratio=%.4f threshold=%.4f",
        stopped_reason,
        len(remaining),
        _oov_ratio(len(remaining), original_word_count),
        oov_ratio_threshold,
    )
    return OptimizeResult(
        final_text=current_text,
        is_compliant=is_compliant,
        rounds=tuple(rounds),
        remaining_oov_hits=tuple(remaining),
        stopped_reason=stopped_reason,
    )


def _detect_oov_words(
    text: str,
    vocab_index: VocabIndex,
    vocab_level: str | int,
    mode: OOVDetectorMode,
    api_client: OutOfWordApiClient | None,
    context: str,
    lemmatizer: Lemmatizer,
    cached_text: str | None = None,
    cached_oov_hits: list[OOVHit] | None = None,
) -> list[OOVHit]:
    if cached_text == text and cached_oov_hits is not None:
        logger.info("Reusing cached OOV detection hits=%d", len(cached_oov_hits))
        return cached_oov_hits
    detect_started = time.perf_counter()
    if mode == "api":
        hits = detect_oov_words_via_api(text, level=vocab_level, context=context, client=api_client, lemmatizer=lemmatizer)
        logger.info("OOV detection complete mode=api hits=%d elapsed_ms=%.1f", len(hits), _elapsed_ms(detect_started))
        return hits
    if mode == "local":
        hits = detect_oov_words(text, vocab_index, lemmatizer=lemmatizer)
        logger.info("OOV detection complete mode=local hits=%d elapsed_ms=%.1f", len(hits), _elapsed_ms(detect_started))
        return hits
    raise ValueError(f"Unsupported oov_detector_mode: {mode!r}. Expected 'api' or 'local'.")


def _build_provided_oov_hits(text: str, words: Sequence[str], lemmatizer: Lemmatizer) -> list[OOVHit]:
    sentence_spans = _sentence_spans(text)
    hits: list[OOVHit] = []
    seen: set[str] = set()

    for word in words:
        normalized_word = _normalize_token(word)
        if not normalized_word or normalized_word in seen:
            continue
        seen.add(normalized_word)

        matches = _find_word_occurrences(text, normalized_word)
        if not matches:
            matches = [(-1, -1, word)]

        start, end, token = matches[0]
        normalized = _normalize_token(token)
        hits.append(
            OOVHit(
                token=token,
                normalized=normalized,
                lemma_candidates=lemmatizer.candidates(normalized),
                pos_guess=_guess_pos(normalized),
                start=start,
                end=end,
                sentence=_sentence_for_position(sentence_spans, start) if start >= 0 else "",
            )
        )

    return hits


def _count_words(text: str) -> int:
    return sum(1 for _ in TOKEN_RE.finditer(text))


def _oov_ratio(oov_count: int, word_count: int) -> float:
    if word_count <= 0:
        return 0.0 if oov_count == 0 else 1.0
    return oov_count / word_count


def _is_oov_compliant(oov_count: int, word_count: int, threshold: float) -> bool:
    if oov_count == 0:
        return True
    return _oov_ratio(oov_count, word_count) <= threshold


def _rewrite_text(
    llm_rewriter: LLMRewriter,
    task_prompt: str,
    current_text: str,
    oov_hits: Sequence[OOVHit],
    candidates_by_word: dict[str, tuple[Candidate, ...]],
    temperature: float,
) -> str:
    if _accepts_temperature(llm_rewriter):
        return llm_rewriter(task_prompt, current_text, oov_hits, candidates_by_word, temperature=temperature)
    return llm_rewriter(task_prompt, current_text, oov_hits, candidates_by_word)


def _accepts_temperature(llm_rewriter: LLMRewriter) -> bool:
    try:
        signature = inspect.signature(llm_rewriter)
    except (TypeError, ValueError):
        return False
    return any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD or name == "temperature"
        for name, parameter in signature.parameters.items()
    )


def _initial_temperature(llm_rewriter: LLMRewriter) -> float:
    value = getattr(llm_rewriter, "temperature", 0.0)
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


def _increase_retry_parameters(
    current_top_n: int,
    current_temperature: float,
    top_n_increment: int,
    temperature_increment: float,
    max_temperature: float,
) -> tuple[int, float]:
    return current_top_n + top_n_increment, min(max_temperature, current_temperature + temperature_increment)


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def _candidate_query_text(hit: OOVHit, embedding_provider: EmbeddingProvider) -> str:
    if _uses_text_matching_embedding(embedding_provider):
        return hit.token
    return f'Find simpler allowed words or phrases that can help express the meaning of "{hit.token}".'


def _uses_text_matching_embedding(embedding_provider: EmbeddingProvider) -> bool:
    metadata = embedding_provider.vector_store_metadata()
    if metadata.get("encode_mode") == "text_matching":
        return True
    model_name = str(metadata.get("model_name") or "")
    normalized = model_name.replace("\\", "/").lower()
    return "jina-embeddings-v5-text-nano-text-matching" in normalized


def _find_word_occurrences(text: str, normalized_word: str) -> list[tuple[int, int, str]]:
    return [
        (match.start(), match.end(), match.group(0))
        for match in TOKEN_RE.finditer(text)
        if _normalize_token(match.group(0)) == normalized_word
    ]
