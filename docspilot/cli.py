"""Command line: ``docspilot index | schedule | search | ask | serve | stats | eval``."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import logging
import os
import sys
import time
from pathlib import Path

from .config import PROJECT_ROOT, get_settings
from .sources import load_sources

DEFAULT_GOLDEN = PROJECT_ROOT / "evals" / "golden.yaml"


def _services(settings=None):
    from .service import build_services

    return build_services(settings or get_settings())


def _run_index(services, names: list[str] | None, full: bool) -> list[dict]:
    sources = load_sources(services.settings.sources_path, only=names)
    indexer = services.indexer()
    results = []
    for source in sources:
        stats = asyncio.run(indexer.index_source(source, full=full))
        results.append(stats.as_dict())
    return results


def cmd_index(args) -> int:
    services = _services()
    for stats in _run_index(services, args.source, args.full):
        errors = stats.pop("errors")
        print(json.dumps(stats))
        for err in errors[:5]:
            print(f"  error: {err}", file=sys.stderr)
    print(json.dumps(services.store.counts()))
    return 0


def cmd_schedule(args) -> int:
    """Re-index every day at ``--at`` (UTC). Unchanged pages are skipped, so nightly runs are cheap."""
    services = _services()
    hour, minute = (int(x) for x in args.at.split(":"))
    if args.run_now:
        _run_index(services, args.source, full=False)
    while True:
        now = dt.datetime.now(dt.UTC)
        target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target <= now:
            target += dt.timedelta(days=1)
        logging.info("next indexing run at %s", target.isoformat())
        time.sleep((target - now).total_seconds())
        try:
            for stats in _run_index(services, args.source, full=False):
                logging.info("indexing finished: %s", stats)
        except Exception:  # noqa: BLE001 - keep the scheduler alive
            logging.exception("indexing run failed")


def cmd_search(args) -> int:
    services = _services()
    result = services.retriever.search(args.query, k=args.k, mode=args.mode)
    for i, rc in enumerate(result.chunks, start=1):
        print(f"[{i}] {rc.score:.4f}  {rc.chunk.heading}\n    {rc.chunk.url}")
    print(json.dumps(result.timings_ms))
    return 0


def cmd_ask(args) -> int:
    services = _services()
    if services.generator is None:
        print(services.generator_error, file=sys.stderr)
        return 2
    resp = services.ask(args.question, mode=args.mode)
    if args.json:
        print(resp.model_dump_json(indent=2))
    else:
        print(resp.answer or resp.error)
        print()
        for c in resp.citations:
            print(f"[{c.id}] {c.heading}\n    {c.url}")
        print(f"\n{json.dumps(resp.timings_ms)}")
    return 0 if resp.error is None else 1


def cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run("docspilot.api:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def cmd_stats(args) -> int:
    services = _services()
    print(
        json.dumps({"totals": services.store.counts(), "sources": services.store.source_overview()}, indent=2)
    )
    return 0


def cmd_eval(args) -> int:
    from .evals import eval_answers, eval_retrieval, load_golden, write_report

    settings = get_settings()
    services = _services(settings)
    items = load_golden(args.golden)
    if args.limit and args.limit < len(items):
        # evenly spaced subset, so a small run still covers every topic of the golden set
        step = len(items) / args.limit
        items = [items[int(i * step)] for i in range(args.limit)]
    out = Path(args.out)

    if args.kind == "retrieval":
        modes = args.modes.split(",")
        report = eval_retrieval(services.retriever, items, modes=modes, k=args.k)
        path = write_report(report, out, f"retrieval_k{args.k}")
        lines = [
            f"### Retrieval ({len(items)} questions, k={args.k})",
            "",
            "| mode | Recall@k | Hit@k | MRR@10 |",
            "|---|---|---|---|",
        ]
        for mode, m in report["modes"].items():
            lines.append(f"| {mode} | {m['recall_at_k']:.3f} | {m['hit_at_k']:.3f} | {m['mrr_at_10']:.3f} |")
        print("\n".join(lines))
        print(f"report: {path}")
        _step_summary(lines)
        if args.min_score is not None:
            best = report["modes"][modes[-1]]["recall_at_k"]
            if best < args.min_score:
                print(f"FAILED: {modes[-1]} Recall@{args.k} {best:.3f} < {args.min_score}")
                return 1
        return 0

    if services.generator is None:
        print(services.generator_error, file=sys.stderr)
        return 2
    modes = args.modes.split(",")
    report = eval_answers(services, items, modes=modes, k=args.k, sleep_s=args.sleep)
    path = write_report(report, out, "answers")
    lines = [
        f"### Answer quality ({len(items)} questions, model `{settings.llm_model}`)",
        "",
        "| mode | evaluated | faithfulness | answered | cited | avg latency (s) | skipped (provider errors) |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode, m in report["modes"].items():
        lines.append(
            f"| {mode} | {m['evaluated']} | {m['faithfulness']:.3f} | {m['answered_rate']:.3f} | "
            f"{m['citation_rate']:.3f} | {m['avg_latency_s']} | {m['skipped_provider_errors']} |"
        )
    print("\n".join(lines))
    print(f"report: {path}")
    _step_summary(lines)
    if args.min_score is not None and report["modes"][modes[-1]]["faithfulness"] < args.min_score:
        return 1
    return 0


def _step_summary(lines: list[str]) -> None:
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as fh:
            fh.writelines(line + os.linesep for line in [*lines, ""])


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # model output can contain non-cp1252 characters on Windows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    p = argparse.ArgumentParser(prog="docspilot", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    i = sub.add_parser("index", help="crawl and (incrementally) index sources")
    i.add_argument("--source", action="append", help="only this source (repeatable)")
    i.add_argument("--full", action="store_true", help="ignore caches and re-embed everything")
    i.set_defaults(func=cmd_index)

    s = sub.add_parser("schedule", help="re-index every day at a fixed UTC time")
    s.add_argument("--at", default="02:00")
    s.add_argument("--source", action="append")
    s.add_argument("--run-now", action="store_true")
    s.set_defaults(func=cmd_schedule)

    q = sub.add_parser("search", help="retrieve chunks without generating an answer")
    q.add_argument("query")
    q.add_argument("--k", type=int, default=5)
    q.add_argument("--mode", default="hybrid_rerank")
    q.set_defaults(func=cmd_search)

    a = sub.add_parser("ask", help="answer a question with citations")
    a.add_argument("question")
    a.add_argument("--mode")
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_ask)

    v = sub.add_parser("serve", help="run the API and web UI")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)
    v.add_argument("--reload", action="store_true")
    v.set_defaults(func=cmd_serve)

    t = sub.add_parser("stats", help="index statistics")
    t.set_defaults(func=cmd_stats)

    e = sub.add_parser("eval", help="evaluate retrieval or answers against the golden set")
    e.add_argument("kind", choices=["retrieval", "answers"])
    e.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    e.add_argument("--modes", default=None, help="comma-separated retrieval modes")
    e.add_argument("--k", type=int, default=5)
    e.add_argument("--limit", type=int, help="evenly spaced subset of N questions")
    e.add_argument("--sleep", type=float, default=0.0, help="seconds between questions (rate limits)")
    e.add_argument("--min-score", type=float, help="exit non-zero below this score for the last mode")
    e.add_argument("--out", default="reports")
    e.set_defaults(func=cmd_eval)

    args = p.parse_args(argv)
    if getattr(args, "kind", None) and args.modes is None:
        args.modes = "bm25,dense,hybrid,hybrid_rerank" if args.kind == "retrieval" else "hybrid,hybrid_rerank"
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
