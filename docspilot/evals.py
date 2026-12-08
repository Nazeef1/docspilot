"""Golden-set evaluation.

Retrieval (no LLM): Recall@k, Hit@k and MRR@10 per retrieval mode, where a retrieved chunk counts as
relevant when its page is one of the question's relevant pages.

Answers (LLM): faithfulness in the style of RAGAS. An LLM judge splits the answer into atomic
statements, then checks each statement against the retrieved sources; faithfulness is the share of
statements the sources support. Also reported: how often the assistant answered, and how often an
answer carried citations.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from .retrieval import HybridRetriever


@dataclass
class GoldenItem:
    id: str
    question: str
    relevant: list[str]
    reference: str | None = None
    tags: list[str] = field(default_factory=list)


def norm_url(url: str) -> str:
    return url.split("#", 1)[0].rstrip("/").lower()


def load_golden(path: str | Path) -> list[GoldenItem]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    items = [
        GoldenItem(**{k: v for k, v in q.items() if k in GoldenItem.__dataclass_fields__})
        for q in raw["questions"]
    ]
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in golden set")
    return items


# ---------------------------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------------------------


def retrieval_metrics(retrieved_pages: list[str], relevant: list[str], k: int) -> dict[str, float]:
    rel = {norm_url(u) for u in relevant}
    pages = [norm_url(u) for u in retrieved_pages]
    top_k = set(pages[:k])
    first = next((i for i, p in enumerate(pages[:10], start=1) if p in rel), None)
    return {
        "recall_at_k": len(rel & top_k) / len(rel),
        "hit_at_k": float(bool(rel & top_k)),
        "mrr_at_10": 1.0 / first if first else 0.0,
    }


def eval_retrieval(
    retriever: HybridRetriever, items: list[GoldenItem], modes: list[str], k: int = 5
) -> dict[str, Any]:
    report: dict[str, Any] = {"k": k, "questions": len(items), "modes": {}, "records": []}
    per_item: dict[str, dict[str, Any]] = {i.id: {"id": i.id, "question": i.question} for i in items}
    for mode in modes:
        sums = {"recall_at_k": 0.0, "hit_at_k": 0.0, "mrr_at_10": 0.0}
        latency = 0.0
        for item in items:
            t0 = time.perf_counter()
            result = retriever.search(item.question, k=max(k, 10), mode=mode)
            latency += time.perf_counter() - t0
            pages = [rc.chunk.page_url for rc in result.chunks]
            m = retrieval_metrics(pages, item.relevant, k)
            for key in sums:
                sums[key] += m[key]
            per_item[item.id][mode] = {**m, "top": pages[:k]}
        n = len(items) or 1
        report["modes"][mode] = {key: round(v / n, 4) for key, v in sums.items()}
        report["modes"][mode]["avg_latency_ms"] = round(latency / n * 1000, 1)
    report["records"] = list(per_item.values())
    return report


# ---------------------------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------------------------


class _Statements(BaseModel):
    statements: list[str]


class _Verdict(BaseModel):
    statement: str
    supported: bool


class _Verdicts(BaseModel):
    verdicts: list[_Verdict]


STATEMENTS_PROMPT = """Break the ANSWER into short, self-contained factual statements. Each statement must make sense on
its own (replace pronouns with what they refer to). Ignore citation markers like [1], greetings, and statements
that only say the documentation does not cover something. Code examples count as statements about what the code does.

QUESTION: {question}

ANSWER:
{answer}

Respond with JSON: {{"statements": ["...", "..."]}}"""

VERDICT_PROMPT = """You are checking whether statements are supported by the CONTEXT. A statement is supported only if
the CONTEXT states it or it follows directly from the CONTEXT. Background knowledge does not count.

CONTEXT:
{context}

STATEMENTS:
{statements}

Respond with JSON: {{"verdicts": [{{"statement": "...", "supported": true}}, ...]}} with one verdict per statement, in order."""


def _json_call(
    client, model: str, prompt: str, schema: type[BaseModel], attempts: int = 3, extra: dict | None = None
) -> BaseModel:
    last_error: Exception | None = None
    for _ in range(attempts):
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            **(extra or {}),
            response_format={"type": "json_object"},
        )
        text = resp.choices[0].message.content or ""
        match = re.search(r"\{.*\}", text, re.S)
        try:
            return schema.model_validate(json.loads(match.group(0) if match else text))
        except Exception as e:  # noqa: BLE001
            last_error = e
    raise ValueError(f"judge returned invalid JSON: {last_error}")


def faithfulness(
    client, model: str, question: str, answer: str, contexts: list[str], extra: dict | None = None
) -> tuple[float | None, list]:
    statements = _json_call(
        client, model, STATEMENTS_PROMPT.format(question=question, answer=answer), _Statements, extra=extra
    )
    stmts = [s for s in statements.statements if s.strip()]
    if not stmts:
        return None, []
    context = "\n\n---\n\n".join(contexts)
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(stmts, start=1))
    verdicts = _json_call(
        client, model, VERDICT_PROMPT.format(context=context, statements=numbered), _Verdicts, extra=extra
    )
    pairs = [(v.statement, v.supported) for v in verdicts.verdicts[: len(stmts)]]
    if not pairs:
        return None, []
    return sum(ok for _, ok in pairs) / len(pairs), pairs


PROVIDER_ERRORS = ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError")


def is_provider_error(error: str | None) -> bool:
    """True for failures of the LLM provider (rate limits, outages) rather than of the system under test.
    Such questions are reported as skipped instead of being scored."""
    return bool(error) and any(e in error for e in PROVIDER_ERRORS)


def eval_answers(
    services, items: list[GoldenItem], modes: list[str], k: int = 5, sleep_s: float = 0.0
) -> dict[str, Any]:
    client = services.generator.client
    judge_model = services.settings.judge_model or services.settings.llm_model
    report: dict[str, Any] = {"questions": len(items), "judge_model": judge_model, "modes": {}, "records": []}
    for mode in modes:
        scores, answered, cited, latency, context_hits, evaluated, skipped = [], 0, 0, 0.0, 0, 0, 0
        for item in items:
            t0 = time.perf_counter()
            resp = services.ask(item.question, mode=mode, k=k)
            latency += time.perf_counter() - t0
            rec: dict[str, Any] = {
                "id": item.id,
                "mode": mode,
                "question": item.question,
                "answer": resp.answer,
                "answerable": resp.answerable,
                "citations": [c.url for c in resp.citations],
                "error": resp.error,
            }
            if is_provider_error(resp.error):
                skipped += 1
                rec["skipped"] = True
                report["records"].append(rec)
                print(f"[{mode}] {item.id}: skipped ({resp.error[:120]})", flush=True)
                continue
            evaluated += 1
            rel = {norm_url(u) for u in item.relevant}
            if any(norm_url(s.url) in rel for s in resp.sources):
                context_hits += 1
            if resp.answerable and resp.answer:
                answered += 1
                cited += bool(resp.citations)
                try:
                    score, verdicts = faithfulness(
                        client,
                        judge_model,
                        item.question,
                        resp.answer,
                        [s.text for s in resp.sources],
                        extra=services.settings.llm_extra_args(),
                    )
                except Exception as e:  # noqa: BLE001
                    score, verdicts = None, []
                    rec["judge_error"] = str(e)
                    rec["skipped"] = is_provider_error(f"{e.__class__.__name__}: {e}")
                rec["faithfulness"] = score
                rec["verdicts"] = verdicts
                if score is not None:
                    scores.append(score)
            report["records"].append(rec)
            print(f"[{mode}] {item.id}: faithfulness={rec.get('faithfulness')}", flush=True)
            if sleep_s:
                time.sleep(sleep_s)
        n = evaluated or 1
        report["modes"][mode] = {
            "faithfulness": round(sum(scores) / len(scores), 4) if scores else 0.0,
            "scored": len(scores),
            "answered_rate": round(answered / n, 4),
            "citation_rate": round(cited / answered, 4) if answered else 0.0,
            "context_hit_rate": round(context_hits / n, 4),
            "avg_latency_s": round(latency / n, 2),
            "evaluated": evaluated,
            "skipped_provider_errors": skipped,
        }
    return report


def write_report(report: dict[str, Any], out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path
