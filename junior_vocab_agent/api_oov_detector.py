from __future__ import annotations


import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .lemmatizer import Lemmatizer
from .logging_config import get_logger
from .oov_detector import TOKEN_RE, _guess_pos, _normalize_token, _sentence_for_position, _sentence_spans
from .types import OOVHit
from .vocab_loader import vocab_level_to_check_type

DEFAULT_OUT_OF_WORD_CHECK_URL = "http://essay-correction-inner-api.up366test.cn/vocabulary/out-of-word/check"
logger = get_logger(__name__)


@dataclass(frozen=True)
class OutOfWordApiClient:
    url: str = DEFAULT_OUT_OF_WORD_CHECK_URL
    timeout: float = 10.0

    def check(self, text: str, level: str | int, context: str = "") -> list[str]:
        payload = {
            "checkType": vocab_level_to_check_type(level),
            "checkItems": [{"content": text, "context": context}],
        }
        logger.info("Calling out-of-word API url=%s level=%s text_chars=%d context_chars=%d", self.url, level, len(text), len(context))
        request = Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                response_payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Out-of-word API returned HTTP {exc.code}: {body}") from exc
        except URLError as exc:
            raise RuntimeError(f"Failed to call out-of-word API: {exc.reason}") from exc

        result = response_payload.get("result") or {}
        if result.get("code", 0) != 0:
            message = result.get("message") or "unknown error"
            raise RuntimeError(f"Out-of-word API returned error code {result.get('code')}: {message}")

        data = response_payload.get("data") or []
        if not data:
            logger.info("Out-of-word API returned no data")
            return []
        words = _extract_out_scope_words(data[0].get("outScopeWord") or [])
        logger.info("Out-of-word API raw_oov_count=%d words=%s", len(words), words)
        return words


def detect_oov_words_via_api(
    text: str,
    level: str | int = "junior",
    context: str = "",
    client: OutOfWordApiClient | None = None,
    lemmatizer: Lemmatizer | None = None,
) -> list[OOVHit]:
    client = client or OutOfWordApiClient()
    lemmatizer = lemmatizer or Lemmatizer()
    out_scope_words = client.check(text=text, level=level, context=context)
    if not out_scope_words:
        logger.info("API OOV detection hits=0")
        return []

    sentence_spans = _sentence_spans(text)
    hits: list[OOVHit] = []
    seen: set[tuple[str, int]] = set()

    for word in out_scope_words:
        normalized_word = _normalize_token(word)
        if not normalized_word:
            continue
        matches = _find_word_occurrences(text, normalized_word)
        if not matches:
            matches = [(-1, -1, word)]

        for start, end, token in matches:
            normalized = _normalize_token(token)
            key = (normalized, start)
            if key in seen:
                continue
            seen.add(key)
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

    logger.info("API OOV detection hits=%d words=%s", len(hits), [hit.normalized for hit in hits])
    for hit in hits:
        logger.debug(
            "API OOV hit token=%s normalized=%s lemma_candidates=%s pos=%s span=%s:%s sentence=%s",
            hit.token,
            hit.normalized,
            hit.lemma_candidates,
            hit.pos_guess,
            hit.start,
            hit.end,
            hit.sentence,
        )
    return hits


def _extract_out_scope_words(raw_words: list[Any]) -> list[str]:
    words: list[str] = []
    for item in raw_words:
        if isinstance(item, str):
            value = item
        elif isinstance(item, dict):
            value = str(item.get("word") or item.get("content") or item.get("token") or "")
        else:
            value = str(item)
        value = value.strip()
        if value:
            words.append(value)
    return _dedupe(words)


def _find_word_occurrences(text: str, normalized_word: str) -> list[tuple[int, int, str]]:
    matches: list[tuple[int, int, str]] = []
    for match in TOKEN_RE.finditer(text):
        token = match.group(0)
        if _normalize_token(token) == normalized_word:
            matches.append((match.start(), match.end(), token))
    if matches:
        return matches

    phrase_pattern = re.compile(rf"(?<![A-Za-z]){re.escape(normalized_word)}(?![A-Za-z])", re.IGNORECASE)
    return [(match.start(), match.end(), match.group(0)) for match in phrase_pattern.finditer(text)]


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        key = value.lower()
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result



if __name__ == "__main__":
    detect_oov_words_via_api("I am deeply thankful to you for your courage and kindness during the COVID-19 outbreak, as you stayed in hospitals day and night to care for patients, often giving up time with your own families to protect strangers from COVID-19.")
