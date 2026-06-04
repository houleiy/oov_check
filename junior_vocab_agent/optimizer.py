from __future__ import annotations

from typing import Literal, Sequence

from .api_oov_detector import OutOfWordApiClient, detect_oov_words_via_api
from .lemmatizer import Lemmatizer
from .logging_config import get_logger
from .oov_detector import TOKEN_RE, _guess_pos, _normalize_token, _sentence_for_position, _sentence_spans, detect_oov_words
from .retriever import EmbeddingProvider, retrieve_allowed_candidates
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
    vector_store: object | None = None,
    vocab_level: str | int = "junior",
    oov_detector_mode: OOVDetectorMode = "api",
    api_client: OutOfWordApiClient | None = None,
    context: str = "",
    provided_oov_words: Sequence[str] | None = None,
) -> OptimizeResult:
    current_text = draft_text
    rounds: list[OptimizeRound] = []
    previous_oov_count: int | None = None
    original_word_count = _count_words(draft_text)
    initial_oov_hits = _build_provided_oov_hits(draft_text, provided_oov_words or ())
    effective_oov_detector_mode: OOVDetectorMode = "local" if initial_oov_hits else oov_detector_mode
    if oov_ratio_threshold < 0:
        raise ValueError("oov_ratio_threshold must be greater than or equal to 0.")
    logger.info(
        "Starting optimization vocab_level=%s detector=%s max_rounds=%d oov_ratio_threshold=%.4f top_n=%d text_chars=%d original_words=%d provided_oov=%d",
        vocab_level,
        effective_oov_detector_mode,
        max_rounds,
        oov_ratio_threshold,
        top_n,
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
                mode=effective_oov_detector_mode,
                api_client=api_client,
                context=context,
            )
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
                logger.info("Round %d retrieving candidates for oov=%s", round_index, hit.normalized)
                candidates_by_word[hit.normalized] = tuple(
                    retrieve_allowed_candidates(
                        hit.normalized,
                        vocab_index,
                        embedding_provider,
                        top_n=top_n,
                        vector_store=vector_store,
                    )
                )

        logger.info("Round %d rewriting text", round_index)
        rewritten = llm_rewriter(task_prompt, current_text, oov_hits, candidates_by_word)
        logger.info("Round %d rewrite complete input_chars=%d output_chars=%d", round_index, len(current_text), len(rewritten))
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
            logger.info("Optimization stopped reason=no_text_change round=%d", round_index)
            remaining = _detect_oov_words(
                current_text,
                vocab_index,
                vocab_level=vocab_level,
                mode=effective_oov_detector_mode,
                api_client=api_client,
                context=context,
            )
            return OptimizeResult(
                final_text=current_text,
                is_compliant=False,
                rounds=tuple(rounds),
                remaining_oov_hits=tuple(remaining),
                stopped_reason="no_text_change",
            )

        next_hits = _detect_oov_words(
            rewritten,
            vocab_index,
            vocab_level=vocab_level,
            mode=effective_oov_detector_mode,
            api_client=api_client,
            context=context,
        )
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
        if previous_oov_count is not None and len(next_hits) >= previous_oov_count:
            logger.info("Optimization stopped reason=no_oov_improvement round=%d previous_oov_count=%d next_oov_count=%d", round_index, previous_oov_count, len(next_hits))
            return OptimizeResult(
                final_text=rewritten,
                is_compliant=False,
                rounds=tuple(rounds),
                remaining_oov_hits=tuple(next_hits),
                stopped_reason="no_oov_improvement",
            )

        previous_oov_count = len(oov_hits)
        current_text = rewritten

    remaining = _detect_oov_words(
        current_text,
        vocab_index,
        vocab_level=vocab_level,
        mode=effective_oov_detector_mode,
        api_client=api_client,
        context=context,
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
) -> list[OOVHit]:
    if mode == "api":
        return detect_oov_words_via_api(text, level=vocab_level, context=context, client=api_client)
    if mode == "local":
        return detect_oov_words(text, vocab_index)
    raise ValueError(f"Unsupported oov_detector_mode: {mode!r}. Expected 'api' or 'local'.")


def _build_provided_oov_hits(text: str, words: Sequence[str]) -> list[OOVHit]:
    lemmatizer = Lemmatizer()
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


def _find_word_occurrences(text: str, normalized_word: str) -> list[tuple[int, int, str]]:
    return [
        (match.start(), match.end(), match.group(0))
        for match in TOKEN_RE.finditer(text)
        if _normalize_token(match.group(0)) == normalized_word
    ]
