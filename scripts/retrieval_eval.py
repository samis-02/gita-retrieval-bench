#!/usr/bin/env python3
"""
Which retrieval method finds the labelled verses, measured as hit@5.

tests/eval_set.json holds 50 questions, each labelled with 4 to 12 verses a good answer could
use, 313 labels in all. Every method returns a best-first list of verse references; the
diversity filter (15 candidates, at most 2 per chapter, keep 5) turns it into the five a
language model would choose from. A question is a hit when one of its labelled verses is among
those five; hit@5 counts the questions that hit. hit@8 keeps 8 instead of 5, and hit@15 counts
the unfiltered 15.

Methods:
  bm25-translation   BM25 over each verse's translation. No server.
  bge-question       bge-base-en-v1.5 vectors: the question as written against each verse's
                     translation, ranked by exact cosine similarity over all 701 verses.
                     Needs the embedding server (scripts/embed.sh); EMBEDDING_URL and
                     EMBEDDING_MODEL in the environment point elsewhere.

Usage (via scripts/retrieval-eval.sh):
    retrieval-eval.sh                          # BM25 only: no server
    retrieval-eval.sh -m bge-question bm25-translation
"""

import argparse
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gita_bench.bm25 import Bm25, tokens
from gita_bench.corpus import Corpus, Verse
from gita_bench.retrieval import select_diverse
from gita_bench.vectors import Embed, ExactSearch, server_embedder

REPO_ROOT = Path(__file__).resolve().parent.parent

CORPUS_FILE = REPO_ROOT / "resources" / "gita_besant_1922.jsonl"
EVAL_FILE = REPO_ROOT / "tests" / "eval_set.json"
OUTPUT_FILE = REPO_ROOT / "results" / "retrieval_eval.json"

Search = Callable[[str], list[str]]

POOL = 15  # candidates before the diversity filter
KEEP = 5  # verses the language model chooses from
PER_CHAPTER = 2  # at most this many from any chapter
DEPTH = 40  # how far down each method ranks


def ranked(verses: list[Verse], scores: list[float], limit: int) -> list[str]:
    """References of the ``limit`` best scores. Ties keep corpus order."""
    order = sorted(range(len(verses)), key=lambda i: (-scores[i], i))
    return [verses[i].ref for i in order[:limit]]


def diverse(corpus: Corpus, refs: list[str], keep: int = KEEP) -> list[str]:
    """The diversity filter, on references."""
    verses = [verse for ref in refs if (verse := corpus.get(ref)) is not None]
    return [v.ref for v in select_diverse(verses, limit=keep, max_per_chapter=PER_CHAPTER)]


def bm25_search(verses: list[Verse]) -> Search:
    index = Bm25([tokens(v.translation) for v in verses])
    return lambda question: ranked(verses, index.scores(tokens(question)), DEPTH)


def bge_search(verses: list[Verse], embed: Embed) -> Search:
    """Embeds every translation once, then ranks each question's vector against all of them."""
    started = time.perf_counter()
    search = ExactSearch(embed([v.translation for v in verses]))
    print(f"embedded {len(verses)} verses in {time.perf_counter() - started:.1f} s")

    def run(question: str) -> list[str]:
        (vector,) = embed([question])
        return [verses[i].ref for i in search.nearest(vector, DEPTH)]

    return run


def score(search: Search, corpus: Corpus, questions: list[dict[str, Any]]) -> dict[str, Any]:
    """hit@5, hit@8 and hit@15 of one method over the test questions."""
    hits5 = hits8 = hits15 = 0
    misses = []
    rankings = []
    for number, entry in enumerate(questions, start=1):
        refs = search(entry["question"])[:POOL]
        rankings.append(refs)
        labels = set(entry["verses"])
        if labels & set(diverse(corpus, refs)):
            hits5 += 1
        else:
            misses.append(number)
        if labels & set(diverse(corpus, refs, keep=8)):
            hits8 += 1
        if labels & set(refs):
            hits15 += 1
    return {
        "hit@5": hits5,
        "hit@8": hits8,
        "hit@15": hits15,
        "questions": len(questions),
        "misses": misses,
        "rankings": rankings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="hit@5 of each retrieval method")
    parser.add_argument(
        "-m",
        "--methods",
        nargs="+",
        choices=["bm25-translation", "bge-question"],
        default=["bm25-translation"],
    )
    parser.add_argument("-o", "--output", default=str(OUTPUT_FILE))
    args = parser.parse_args()

    corpus = Corpus.load(CORPUS_FILE)
    verses = corpus.verses
    questions = json.loads(EVAL_FILE.read_text(encoding="utf-8"))["questions"]
    report: dict[str, dict[str, Any]] = {}
    for name in args.methods:
        if name == "bge-question":
            embed = server_embedder(
                os.environ.get("EMBEDDING_URL", "http://127.0.0.1:8081/v1"),
                os.environ.get("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"),
            )
            search = bge_search(verses, embed)
        else:
            search = bm25_search(verses)
        started = time.perf_counter()
        row = score(search, corpus, questions)
        row["seconds"] = round(time.perf_counter() - started, 2)
        report[name] = row
        total = row["questions"]
        print(
            f"{name:18} hit@5 {row['hit@5']}/{total} ({row['hit@5'] / total:.0%})   "
            f"hit@8 {row['hit@8']}/{total}   hit@15 {row['hit@15']}/{total} "
            f"({row['hit@15'] / total:.0%})   {row['seconds']} s"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(output.read_text()) if output.exists() else {}
    existing.update(report)
    output.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
