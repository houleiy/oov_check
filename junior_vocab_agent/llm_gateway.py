from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import requests

from .types import Candidate, OOVHit

DEFAULT_CHAT_COMPLETIONS_URL = "http://ai-gateway-openai.up366demo.cn/v1/chat/completions"
DEFAULT_VENDOR = "ws1"


@dataclass(frozen=True)
class OpenAIChatRewriter:
    bus_key: str
    model_name: str = "gpt-5.2"
    url: str = DEFAULT_CHAT_COMPLETIONS_URL
    vendor: str = DEFAULT_VENDOR
    temperature: float = 0.0
    max_tokens: int = 600
    timeout: float = 60.0

    def __call__(
        self,
        task_prompt: str,
        draft_text: str,
        oov_hits: Sequence[OOVHit],
        candidates_by_word: Mapping[str, Sequence[Candidate]],
        temperature: float | None = None,
    ) -> str:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": self._build_prompt(task_prompt, draft_text, oov_hits, candidates_by_word)}],
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            "busKey": self.bus_key,
            "vender": self.vendor,
        }

        response = requests.post(self.url, headers=headers, json=payload, timeout=self.timeout)
        if response.status_code >= 400:
            raise RuntimeError(f"Chat completion API returned HTTP {response.status_code}: {response.text}")

        data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected chat completion response: {data}") from exc

        return str(content).strip()

    @staticmethod
    def _build_prompt(
        task_prompt: str,
        draft_text: str,
        oov_hits: Sequence[OOVHit],
        candidates_by_word: Mapping[str, Sequence[Candidate]],
    ) -> str:
        lines = [
            "你是英语作文词汇降级改写助手。",
            "任务：在尽量保持原句语义、时态、人称、篇章连贯性、语法正确性的前提下，把超纲词替换或改写为非超纲表达。",
            "候选词非超纲词仅供参考，禁止为了使用候选词而改变原意或生成僵硬的不地道表达。如果候选词与原句语义、词性、搭配不匹配，必须忽略候选词。",
            "如果所有候选非超纲词你都无法使用，你就利用自己的知识贮备，优先使用更简单的改写短语，不要求一定替换成候选词。",
            "至于如何定义“更简单”，你可以参考候选词的词汇难度。",
            "要求：只输出改写后的英文文本，不要解释，不要输出候选词列表。",
            "",
            f"原始任务：{task_prompt}",
            f"待改写文本：{draft_text}",
            "",
            "超纲词和可选非超纲候选词：",
        ]

        for hit in oov_hits:
            candidates = candidates_by_word.get(hit.normalized, ())
            candidate_text = ", ".join(_format_candidate(candidate) for candidate in candidates) or "无候选词"
            sentence = f"；所在句：{hit.sentence}" if hit.sentence else ""
            lines.append(f"- {hit.token} ({hit.normalized}){sentence}；候选：{candidate_text}")

        return "\n".join(lines)


def _format_candidate(candidate: Candidate) -> str:
    details = []
    if candidate.pos:
        details.append(candidate.pos)
    if candidate.definition:
        details.append(candidate.definition)
    suffix = f" ({'; '.join(details)})" if details else ""
    return f"{candidate.word}{suffix}"
