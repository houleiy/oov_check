from __future__ import annotations

import re
from dataclasses import dataclass

from .lemmatizer import Lemmatizer
from .logging_config import get_logger
from .types import OOVHit, VocabIndex

TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENTENCE_RE = re.compile(r"[^.!?]+[.!?]?")
logger = get_logger(__name__)

CONTRACTIONS: dict[str, tuple[str, ...]] = {
    "i'm": ("i", "am"),
    "you're": ("you", "are"),
    "he's": ("he", "is"),
    "she's": ("she", "is"),
    "it's": ("it", "is"),
    "we're": ("we", "are"),
    "they're": ("they", "are"),
    "isn't": ("is", "not"),
    "aren't": ("are", "not"),
    "wasn't": ("was", "not"),
    "weren't": ("were", "not"),
    "don't": ("do", "not"),
    "doesn't": ("does", "not"),
    "didn't": ("did", "not"),
    "can't": ("can", "not"),
    "couldn't": ("could", "not"),
    "won't": ("will", "not"),
    "wouldn't": ("would", "not"),
    "shouldn't": ("should", "not"),
    "haven't": ("have", "not"),
    "hasn't": ("has", "not"),
    "hadn't": ("had", "not"),
    "i'll": ("i", "will"),
    "you'll": ("you", "will"),
    "we'll": ("we", "will"),
    "they'll": ("they", "will"),
    "i've": ("i", "have"),
    "you've": ("you", "have"),
    "we've": ("we", "have"),
    "they've": ("they", "have"),
}

FUNCTION_WORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "because",
    "so",
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "from",
    "with",
    "by",
    "as",
    "than",
    "this",
    "that",
    "these",
    "those",
    "i",
    "you",
    "he",
    "she",
    "it",
    "we",
    "they",
    "me",
    "him",
    "her",
    "us",
    "them",
    "my",
    "your",
    "his",
    "its",
    "our",
    "their",
    "not",
}


@dataclass(frozen=True)
class _SentenceSpan:
    text: str
    start: int
    end: int


def detect_oov_words(
    text: str,
    vocab_index: VocabIndex,
    focus_pos: tuple[str, ...] = ("noun", "verb", "adjective", "adverb"),
    lemmatizer: Lemmatizer | None = None,
) -> list[OOVHit]:
    del focus_pos  # First version keeps the public hook, but uses lexical heuristics instead of a POS model.
    lemmatizer = lemmatizer or Lemmatizer()
    hits: list[OOVHit] = []
    seen: set[tuple[str, int]] = set()
    sentence_spans = _sentence_spans(text)

    for match in TOKEN_RE.finditer(text):
        token = match.group(0)
        normalized = _normalize_token(token)
        if _should_skip_token(token, normalized, text, match.start(), vocab_index):
            continue

        expanded = CONTRACTIONS.get(normalized)
        if expanded:
            if vocab_index.contains_any(expanded):
                continue

        lemma_candidates = lemmatizer.candidates(normalized)
        if vocab_index.contains_any(lemma_candidates):
            continue

        key = (normalized, match.start())
        if key in seen:
            continue
        seen.add(key)
        hits.append(
            OOVHit(
                token=token,
                normalized=normalized,
                lemma_candidates=lemma_candidates,
                pos_guess=_guess_pos(normalized),
                start=match.start(),
                end=match.end(),
                sentence=_sentence_for_position(sentence_spans, match.start()),
            )
        )

    logger.info("Local OOV detection hits=%d words=%s", len(hits), [hit.normalized for hit in hits])
    for hit in hits:
        logger.debug(
            "Local OOV hit token=%s normalized=%s lemma_candidates=%s pos=%s span=%s:%s sentence=%s",
            hit.token,
            hit.normalized,
            hit.lemma_candidates,
            hit.pos_guess,
            hit.start,
            hit.end,
            hit.sentence,
        )
    return hits


def _normalize_token(token: str) -> str:
    token = token.lower().strip("'")
    if token.endswith("'s"):
        token = token[:-2]
    elif token.endswith("s'"):
        token = token[:-1]
    return token


def _should_skip_token(token: str, normalized: str, text: str, start: int, vocab_index: VocabIndex) -> bool:
    if not normalized or len(normalized) == 1:
        return True
    if normalized in FUNCTION_WORDS:
        return True
    if vocab_index.contains(normalized):
        return True
    if _is_probable_proper_noun(token, text, start):
        return True
    return False


def _is_probable_proper_noun(token: str, text: str, start: int) -> bool:
    del text, start
    if not token[:1].isupper() or token.isupper():
        return False
    return True


def _guess_pos(word: str) -> str:
    if word.endswith("ly"):
        return "adverb"
    if word.endswith(("ing", "ed", "en", "ize", "ise")):
        return "verb"
    if word.endswith(("ful", "less", "able", "ible", "ous", "ive", "al", "ic")):
        return "adjective"
    if word.endswith(("tion", "sion", "ment", "ness", "ity", "er", "or")):
        return "noun"
    return "unknown"


def _sentence_spans(text: str) -> list[_SentenceSpan]:
    spans: list[_SentenceSpan] = []
    for match in SENTENCE_RE.finditer(text):
        sentence = match.group(0).strip()
        if sentence:
            spans.append(_SentenceSpan(sentence, match.start(), match.end()))
    return spans


def _sentence_for_position(spans: list[_SentenceSpan], position: int) -> str:
    for span in spans:
        if span.start <= position < span.end:
            return span.text
    return ""
