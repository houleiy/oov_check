from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class VocabEntry:
    word: str
    source: str
    definition: str = ""
    pos: str = ""


@dataclass
class VocabIndex:
    entries: dict[str, VocabEntry] = field(default_factory=dict)
    phrases: set[str] = field(default_factory=set)

    def add(self, entry: VocabEntry) -> None:
        normalized = entry.word.strip().lower()
        if not normalized:
            return
        self.entries.setdefault(normalized, VocabEntry(normalized, entry.source, entry.definition, entry.pos))
        if " " in normalized:
            self.phrases.add(normalized)

    def contains(self, word: str) -> bool:
        return word.strip().lower() in self.entries

    def contains_any(self, words: Iterable[str]) -> bool:
        return any(self.contains(word) for word in words)

    def get(self, word: str) -> VocabEntry | None:
        return self.entries.get(word.strip().lower())

    def words(self) -> list[str]:
        return list(self.entries.keys())

    def __len__(self) -> int:
        return len(self.entries)


@dataclass(frozen=True)
class OOVHit:
    token: str
    normalized: str
    lemma_candidates: tuple[str, ...]
    pos_guess: str
    start: int
    end: int
    sentence: str


@dataclass(frozen=True)
class Candidate:
    word: str
    score: float
    definition: str = ""
    source: str = ""
    pos: str = ""


@dataclass(frozen=True)
class OptimizeRound:
    round_index: int
    input_text: str
    output_text: str
    oov_hits: tuple[OOVHit, ...]
    candidates_by_word: Mapping[str, tuple[Candidate, ...]]


LLMRewriter = Callable[[str, str, Sequence[OOVHit], Mapping[str, Sequence[Candidate]]], str]


@dataclass(frozen=True)
class OptimizeResult:
    final_text: str
    is_compliant: bool
    rounds: tuple[OptimizeRound, ...]
    remaining_oov_hits: tuple[OOVHit, ...]
    stopped_reason: str
