from __future__ import annotations

from collections import OrderedDict


IRREGULAR_FORMS: dict[str, tuple[str, ...]] = {
    "am": ("be",),
    "are": ("be",),
    "is": ("be",),
    "was": ("be",),
    "were": ("be",),
    "been": ("be",),
    "being": ("be",),
    "has": ("have",),
    "had": ("have",),
    "does": ("do",),
    "did": ("do",),
    "done": ("do",),
    "went": ("go",),
    "gone": ("go",),
    "got": ("get",),
    "gotten": ("get",),
    "bought": ("buy",),
    "brought": ("bring",),
    "caught": ("catch",),
    "taught": ("teach",),
    "thought": ("think",),
    "fought": ("fight",),
    "found": ("find",),
    "left": ("leave",),
    "lost": ("lose",),
    "made": ("make",),
    "met": ("meet",),
    "paid": ("pay",),
    "said": ("say",),
    "saw": ("see",),
    "seen": ("see",),
    "sent": ("send",),
    "sat": ("sit",),
    "stood": ("stand",),
    "took": ("take",),
    "taken": ("take",),
    "told": ("tell",),
    "wrote": ("write",),
    "written": ("write",),
    "ate": ("eat",),
    "eaten": ("eat",),
    "gave": ("give",),
    "given": ("give",),
    "knew": ("know",),
    "known": ("know",),
    "spoke": ("speak",),
    "spoken": ("speak",),
    "ran": ("run",),
    "swam": ("swim",),
    "began": ("begin",),
    "begun": ("begin",),
    "children": ("child",),
    "men": ("man",),
    "women": ("woman",),
    "teeth": ("tooth",),
    "feet": ("foot",),
    "mice": ("mouse",),
    "people": ("person", "people"),
    "better": ("good", "well"),
    "best": ("good", "well"),
    "worse": ("bad", "badly"),
    "worst": ("bad", "badly"),
    "more": ("many", "much"),
    "most": ("many", "much"),
    "less": ("little",),
    "least": ("little",),
}


class Lemmatizer:
    def candidates(self, word: str) -> tuple[str, ...]:
        normalized = word.strip().lower().strip("'")
        if not normalized:
            return tuple()

        candidates: OrderedDict[str, None] = OrderedDict()
        candidates[normalized] = None

        for lemma in IRREGULAR_FORMS.get(normalized, tuple()):
            candidates[lemma] = None

        for lemma in self._regular_candidates(normalized):
            candidates[lemma] = None

        return tuple(candidates.keys())

    def _regular_candidates(self, word: str) -> list[str]:
        results: list[str] = []

        if len(word) > 4 and word.endswith("ies"):
            results.append(word[:-3] + "y")
        if len(word) > 3 and word.endswith("ves"):
            results.append(word[:-3] + "f")
            results.append(word[:-3] + "fe")
        if len(word) > 3 and word.endswith("es"):
            results.append(word[:-2])
        if len(word) > 2 and word.endswith("s") and not word.endswith("ss"):
            results.append(word[:-1])

        if len(word) > 5 and word.endswith("ying"):
            results.append(word[:-4] + "ie")
        if len(word) > 4 and word.endswith("ing"):
            stem = word[:-3]
            results.append(stem)
            results.append(stem + "e")
            if len(stem) >= 2 and stem[-1] == stem[-2]:
                results.append(stem[:-1])

        if len(word) > 4 and word.endswith("ied"):
            results.append(word[:-3] + "y")
        if len(word) > 3 and word.endswith("ed"):
            stem = word[:-2]
            results.append(stem)
            results.append(stem + "e")
            if len(stem) >= 2 and stem[-1] == stem[-2]:
                results.append(stem[:-1])

        if len(word) > 4 and word.endswith("ier"):
            results.append(word[:-3] + "y")
        if len(word) > 5 and word.endswith("iest"):
            results.append(word[:-4] + "y")
        if len(word) > 4 and word.endswith("er"):
            stem = word[:-2]
            results.append(stem)
            if len(stem) >= 2 and stem[-1] == stem[-2]:
                results.append(stem[:-1])
        if len(word) > 5 and word.endswith("est"):
            stem = word[:-3]
            results.append(stem)
            if len(stem) >= 2 and stem[-1] == stem[-2]:
                results.append(stem[:-1])

        if len(word) > 4 and word.endswith("ly"):
            stem = word[:-2]
            results.append(stem)
            if stem.endswith("i"):
                results.append(stem[:-1] + "y")

        return [item for item in results if item and item != word]
