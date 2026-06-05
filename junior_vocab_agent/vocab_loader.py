from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from openpyxl import load_workbook

from .logging_config import get_logger
from .types import VocabEntry, VocabIndex

logger = get_logger(__name__)

VOCAB_1600_FILENAME = "data/修改版-字母序-新课标1600词词表新.xlsx"
VOCAB_3100_FILENAME = "data/新课标3100词词表-课标分级--.xlsx"
VOCAB_502_SHEET = "高中必修课程502词（一星词）"

LEVEL_JUNIOR = "junior"
LEVEL_HIGH = "high"
LEVEL_CET4 = "cet4"

_JUNIOR_FILES = (
    "data/初中/MiddleSchoolVocabulary_1600.txt",
    "data/初中/JuniorHighSchoolVocabulary.txt",
    "data/初中/初中新课标1600词词表_拆分去重版.txt",
    "data/初中/初中教材词汇汇总去重.txt",
)
_HIGH_FILES = (
    "data/高中/MiddleSchoolVocabulary_3000.txt",
    "data/高中/MiddleSchoolVocabulary_4000.txt",
    "data/高中/MiddleSchoolVocabularySupplement.txt",
    "data/高中/高中教材词汇汇总_去重.txt",
)
_CET4_FILES = (
    "data/大学四级/四级完整词汇去重版.txt",
)

VOCAB_LEVEL_FILES: dict[str, tuple[str, ...]] = {
    LEVEL_JUNIOR: _JUNIOR_FILES,
    LEVEL_HIGH: _JUNIOR_FILES + _HIGH_FILES,
    LEVEL_CET4: _JUNIOR_FILES + _HIGH_FILES + _CET4_FILES,
}


def load_vocab_1600_502(base_dir: str | Path) -> VocabIndex:
    """Legacy workbook loader kept for compatibility.

    New code should prefer load_vocab_by_level(), which reads the data/*.txt
    word lists used by the out-of-scope-word service.
    """
    base_path = Path(base_dir)
    vocab = VocabIndex()
    logger.info("Loading legacy workbook vocab from base_dir=%s", base_path)

    _load_sheet(
        path=_resolve_vocab_path(base_path, VOCAB_1600_FILENAME),
        sheet_name=None,
        word_header="单词",
        definition_header="释义",
        source="new_standard_1600",
        vocab=vocab,
    )
    _load_sheet(
        path=_resolve_vocab_path(base_path, VOCAB_3100_FILENAME),
        sheet_name=VOCAB_502_SHEET,
        word_header="词汇",
        definition_header="释义",
        source="high_school_required_502",
        vocab=vocab,
    )
    logger.info("Loaded legacy workbook vocab entries=%d", len(vocab))
    return vocab


def load_vocab_by_level(base_dir: str | Path, level: str | int = LEVEL_JUNIOR) -> VocabIndex:
    """Load allowed vocabulary from data/*.txt for a target level.

    Levels are inclusive: high contains junior words, and cet4 contains both
    junior and high school words.
    """
    normalized_level = normalize_vocab_level(level)
    base_path = Path(base_dir)
    vocab = VocabIndex()
    logger.info("Loading vocab level=%s base_dir=%s", normalized_level, base_path)

    for relative_path in VOCAB_LEVEL_FILES[normalized_level]:
        _load_text_vocab(
            path=_resolve_vocab_path(base_path, relative_path),
            source=relative_path.replace("\\", "/"),
            vocab=vocab,
        )

    logger.info("Loaded vocab level=%s unique_entries=%d", normalized_level, len(vocab))
    return vocab


def normalize_vocab_level(level: str | int) -> str:
    aliases = {
        1: LEVEL_JUNIOR,
        2: LEVEL_HIGH,
        3: LEVEL_CET4,
        "1": LEVEL_JUNIOR,
        "2": LEVEL_HIGH,
        "3": LEVEL_CET4,
        "junior": LEVEL_JUNIOR,
        "junior_high": LEVEL_JUNIOR,
        "初中": LEVEL_JUNIOR,
        "high": LEVEL_HIGH,
        "senior_high": LEVEL_HIGH,
        "高中": LEVEL_HIGH,
        "cet4": LEVEL_CET4,
        "college": LEVEL_CET4,
        "大学": LEVEL_CET4,
        "大学四级": LEVEL_CET4,
        "四级": LEVEL_CET4,
    }
    key = level.strip().lower() if isinstance(level, str) else level
    if key not in aliases:
        raise ValueError(f"Unsupported vocabulary level: {level!r}. Expected junior/high/cet4 or 1/2/3.")
    return aliases[key]


def vocab_level_to_check_type(level: str | int) -> int:
    normalized_level = normalize_vocab_level(level)
    return {LEVEL_JUNIOR: 1, LEVEL_HIGH: 2, LEVEL_CET4: 3}[normalized_level]


def _resolve_vocab_path(base_path: Path, filename: str) -> Path:
    candidates = [base_path / filename, base_path / "data" / filename]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _load_text_vocab(path: Path, source: str, vocab: VocabIndex) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Vocabulary text file not found: {path}")

    before_count = len(vocab)
    line_count = 0
    parsed_count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        line_count += 1
        value = line.strip()
        if not value:
            continue
        for word in normalize_vocab_cell(value):
            if re.search(r"[a-z]", word):
                parsed_count += 1
                vocab.add(VocabEntry(word=word, source=source))
    logger.info(
        "Loaded vocab file=%s lines=%d parsed_words=%d added_unique=%d total_unique=%d",
        path,
        line_count,
        parsed_count,
        len(vocab) - before_count,
        len(vocab),
    )


def _load_sheet(
    path: Path,
    sheet_name: str | None,
    word_header: str,
    definition_header: str,
    source: str,
    vocab: VocabIndex,
) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Vocabulary workbook not found: {path}")

    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook[sheet_name] if sheet_name else workbook.worksheets[0]
    before_count = len(vocab)
    row_count = 0
    parsed_count = 0

    headers = [cell.value for cell in next(sheet.iter_rows(min_row=1, max_row=1))]
    word_col = _find_header_index(headers, word_header)
    definition_col = _find_header_index(headers, definition_header, required=False)

    for row in sheet.iter_rows(min_row=2, values_only=True):
        row_count += 1
        raw_word = row[word_col] if word_col < len(row) else None
        if raw_word is None:
            continue
        definition = ""
        if definition_col is not None and definition_col < len(row) and row[definition_col] is not None:
            definition = str(row[definition_col]).strip()
        for word in normalize_vocab_cell(str(raw_word)):
            parsed_count += 1
            vocab.add(VocabEntry(word=word, source=source, definition=definition, pos=_guess_pos_from_definition(definition)))
    logger.info(
        "Loaded workbook vocab file=%s sheet=%s rows=%d parsed_words=%d added_unique=%d total_unique=%d",
        path,
        sheet.title,
        row_count,
        parsed_count,
        len(vocab) - before_count,
        len(vocab),
    )


def _find_header_index(headers: list[object], header: str, required: bool = True) -> int | None:
    for index, value in enumerate(headers):
        if str(value).strip() == header:
            return index
    if required:
        raise ValueError(f"Header not found: {header}")
    return None


def normalize_vocab_cell(value: str) -> list[str]:
    cleaned = value.strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return []

    variants: list[str] = []
    for part in re.split(r"[,;，；]", cleaned):
        part = part.strip()
        if not part:
            continue
        if "/" in part and re.fullmatch(r"[a-z.]+/[a-z.]+", part):
            variants.extend(piece for piece in part.split("/") if piece)
        variants.append(part)

    return _dedupe(variants)


def _guess_pos_from_definition(definition: str) -> str:
    markers = {
        "noun": ("n.", "n，"),
        "adverb": ("adv.",),
        "adjective": ("adj.",),
        "verb": ("vt. & vi.", "vt.", "vi.", "v.", "aux."),
    }
    for pos, candidates in markers.items():
        if any(marker in definition for marker in candidates):
            return pos
    return ""


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result
