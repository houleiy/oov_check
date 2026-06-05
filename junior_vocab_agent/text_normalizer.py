from __future__ import annotations

import unicodedata


PUNCTUATION_TRANSLATION = str.maketrans(
    {
        "，": ",",
        "。": ".",
        "！": "!",
        "？": "?",
        "；": ";",
        "：": ":",
        "、": ",",
        "（": "(",
        "）": ")",
        "【": "[",
        "】": "]",
        "［": "[",
        "］": "]",
        "｛": "{",
        "｝": "}",
        "《": '"',
        "》": '"',
        "〈": '"',
        "〉": '"',
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "「": '"',
        "」": '"',
        "『": '"',
        "』": '"',
        "—": "-",
        "–": "-",
        "…": "...",
        "～": "~",
        "·": ".",
    }
)


def normalize_input_text(text: str) -> str:
    """Convert full-width and Chinese punctuation to English punctuation."""
    return unicodedata.normalize("NFKC", text).translate(PUNCTUATION_TRANSLATION)
