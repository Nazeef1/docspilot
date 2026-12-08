"""Grounded answer generation with inline citations."""

from __future__ import annotations

import json
import logging
import re
import time
from importlib import resources
from typing import Any

import openai
from pydantic import BaseModel, Field, ValidationError

from .config import Settings
from .retrieval import RetrievedChunk

log = logging.getLogger(__name__)

_CITE_GROUP = re.compile(r"([ \t]?)\[(\d+(?:\s*,\s*\d+)*)\]")
MAX_SOURCE_CHARS = 2400


class LLMAnswer(BaseModel):
    answer: str = Field(min_length=1)
    answerable: bool = True


class Citation(BaseModel):
    id: int
    url: str
    title: str
    heading: str
    snippet: str


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0


class GeneratedAnswer(BaseModel):
    answer: str
    answerable: bool
    citations: list[Citation]
    usage: Usage
    generation_ms: float
    error: str | None = None


def load_prompt() -> str:
    return resources.files("docspilot").joinpath("prompts/answer.md").read_text(encoding="utf-8")


def format_sources(chunks: list[RetrievedChunk]) -> str:
    parts = []
    for i, rc in enumerate(chunks, start=1):
        c = rc.chunk
        body = c.text if len(c.text) <= MAX_SOURCE_CHARS else c.text[:MAX_SOURCE_CHARS] + " …"
        parts.append(f"[{i}] {c.heading}\nURL: {c.url}\n{body}")
    return "\n\n---\n\n".join(parts)


def normalize_citations(answer: str, n_sources: int) -> tuple[str, list[int]]:
    """Rewrite "[1, 2]" as "[1][2]", drop references to sources that don't exist,
    and return the cited source numbers in order of first appearance."""
    cited: list[int] = []

    def repl(m: re.Match) -> str:
        nums = [int(x) for x in re.split(r"\s*,\s*", m.group(2))]
        valid = [n for n in nums if 1 <= n <= n_sources]
        for n in valid:
            if n not in cited:
                cited.append(n)
        if not valid:
            return ""  # drop the marker together with the space before it
        return m.group(1) + "".join(f"[{n}]" for n in valid)

    cleaned = _CITE_GROUP.sub(repl, answer)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    return cleaned.strip(), cited


def _parse(content: str | None) -> LLMAnswer:
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in response")
    return LLMAnswer.model_validate(json.loads(text[start : end + 1]))


class AnswerGenerator:
    def __init__(self, settings: Settings, client: Any | None = None):
        self.settings = settings
        self.system_prompt = load_prompt()
        if client is None:
            if not settings.llm_api_key:
                raise RuntimeError("No LLM API key configured. Set GROQ_API_KEY (or DOCSPILOT_LLM_API_KEY).")
            client = openai.OpenAI(
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key,
                timeout=settings.llm_timeout_s,
                max_retries=6,  # free-tier rate limits: the SDK honours Retry-After
            )
        self.client = client

    def generate(self, question: str, chunks: list[RetrievedChunk], max_attempts: int = 3) -> GeneratedAnswer:
        started = time.perf_counter()
        usage = Usage()
        if not chunks:
            return GeneratedAnswer(
                answer="I couldn't find anything relevant in the indexed documentation.",
                answerable=False,
                citations=[],
                usage=usage,
                generation_ms=0.0,
            )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Sources:\n\n{format_sources(chunks)}\n\nQuestion: {question}"},
        ]
        parsed: LLMAnswer | None = None
        error: str | None = None
        for _ in range(max_attempts):
            try:
                resp = self.client.chat.completions.create(
                    model=self.settings.llm_model,
                    messages=messages,
                    temperature=self.settings.llm_temperature,
                    **self.settings.llm_extra_args(),
                    max_tokens=self.settings.max_answer_tokens,
                    response_format={"type": "json_object"},
                )
            except openai.APIError as e:
                error = f"LLM request failed: {e.__class__.__name__}: {getattr(e, 'message', e)}"
                break
            usage.llm_calls += 1
            if resp.usage:
                usage.prompt_tokens += resp.usage.prompt_tokens or 0
                usage.completion_tokens += resp.usage.completion_tokens or 0
            content = resp.choices[0].message.content
            try:
                parsed = _parse(content)
                break
            except (ValueError, ValidationError) as e:
                # retry on parse failure, telling the model what was wrong
                error = f"invalid model output: {e}"
                messages += [
                    {"role": "assistant", "content": content or ""},
                    {
                        "role": "user",
                        "content": 'That was not valid. Reply with only a JSON object: {"answer": "...", "answerable": true}',
                    },
                ]

        elapsed = round((time.perf_counter() - started) * 1000, 1)
        if parsed is None:
            return GeneratedAnswer(
                answer="", answerable=False, citations=[], usage=usage, generation_ms=elapsed, error=error
            )

        answer, cited = normalize_citations(parsed.answer, len(chunks))
        citations = [
            Citation(
                id=n,
                url=chunks[n - 1].chunk.url,
                title=chunks[n - 1].chunk.title,
                heading=chunks[n - 1].chunk.heading,
                snippet=chunks[n - 1].chunk.text[:300],
            )
            for n in cited
        ]
        answerable = parsed.answerable and bool(citations)
        return GeneratedAnswer(
            answer=answer, answerable=answerable, citations=citations, usage=usage, generation_ms=elapsed
        )
