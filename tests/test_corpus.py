"""The corpus, keyword search and diversity filter, on the real verse file."""

import json
from pathlib import Path

import pytest

from gita_bench.bm25 import stem, tokens
from gita_bench.corpus import Corpus, Verse
from gita_bench.retrieval import select_diverse
from scripts.retrieval_eval import CORPUS_FILE, bm25_search


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return Corpus.load(CORPUS_FILE)


def pick(corpus: Corpus, *refs: str) -> list[Verse]:
    verses = [corpus.get(ref) for ref in refs]
    assert None not in verses, refs
    return [verse for verse in verses if verse is not None]


def refs(verses: list[Verse]) -> list[str]:
    return [verse.ref for verse in verses]


# ── The corpus ──────────────────────────────────────────────────────────


def test_the_corpus_is_besants_701_verses_each_with_its_sanskrit(corpus: Corpus) -> None:
    assert len(corpus.verses) == 701
    verse = corpus.get("2.47")
    assert verse is not None
    assert verse.translation.startswith("Thy business is with the action only")
    assert verse.sanskrit.startswith("कर्मण्येवाधिकारस्ते")
    assert all(v.translation and v.sanskrit for v in corpus.verses)


@pytest.mark.parametrize("ref", ["19.3", "2.73", "0.1", "2.047", "02.47", "2_47", ""])
def test_a_reference_the_corpus_lacks_finds_nothing(corpus: Corpus, ref: str) -> None:
    assert corpus.get(ref) is None
    assert ref not in corpus


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    row = {"chapter": 2, "verse": 47, "translation": " Act. "}
    path = tmp_path / "gita.jsonl"
    path.write_text("\n" + json.dumps(row) + "\n\n", encoding="utf-8")

    assert Corpus.load(path).verses == [Verse(2, 47, "", "Act.")]


# ── Keyword search ──────────────────────────────────────────────────────


def test_the_stemmer_strips_common_suffixes_and_the_tokenizer_drops_stopwords() -> None:
    assert stem("worries") == "worry"
    assert stem("acting") == "act"
    assert stem("is") == "is"  # too short to strip
    assert tokens("Act, without the fruits!") == ["act", "without", "fruit"]


def test_ties_keep_corpus_order(corpus: Corpus) -> None:
    # No word of this query is in any translation: every score is 0.
    assert bm25_search(corpus.verses)("zzz qqq")[:3] == ["1.1", "1.2", "1.3"]


# ── The diversity filter ────────────────────────────────────────────────


def test_at_most_two_a_chapter_then_the_best_leftovers_fill_the_gap(corpus: Corpus) -> None:
    varied = pick(corpus, "2.47", "2.48", "2.49", "3.19", "6.5", "12.13")
    assert refs(select_diverse(varied, limit=5, max_per_chapter=2)) == [
        "2.47",
        "2.48",
        "3.19",
        "6.5",
        "12.13",
    ]
    # Two chapters only: the cap yields four, and the best leftover, 2.49, keeps its place.
    two_chapters = pick(corpus, "2.47", "2.48", "2.49", "3.19", "3.20", "2.50")
    assert refs(select_diverse(two_chapters, limit=5, max_per_chapter=2)) == [
        "2.47",
        "2.48",
        "2.49",
        "3.19",
        "3.20",
    ]
    assert refs(select_diverse(pick(corpus, "1.1"), limit=5, max_per_chapter=2)) == ["1.1"]
