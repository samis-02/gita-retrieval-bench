"""The harness: the test set, its scoring, and both methods. The embedding server is faked;
its real run is scripts/retrieval-eval.sh -m bge-question on a machine running scripts/embed.sh."""

import json

import pytest

from gita_bench.corpus import Corpus
from gita_bench.vectors import ExactSearch
from scripts import retrieval_eval as rv


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return Corpus.load(rv.CORPUS_FILE)


@pytest.fixture(scope="module")
def questions() -> list[dict[str, object]]:
    data: list[dict[str, object]] = json.loads(rv.EVAL_FILE.read_text(encoding="utf-8"))[
        "questions"
    ]
    return data


def test_the_test_set_is_50_questions_with_313_labels_all_in_the_corpus(
    corpus: Corpus, questions: list[dict[str, list[str]]]
) -> None:
    labels = [ref for q in questions for ref in q["verses"]]
    assert len(questions) == 50
    assert len(labels) == 313
    assert all(4 <= len(q["verses"]) <= 12 for q in questions)
    assert all(ref in corpus for ref in labels)


def test_keyword_search_finds_three_of_fifty(
    corpus: Corpus, questions: list[dict[str, object]]
) -> None:
    """The figure in the README; a change to the tokenizer, scoring, tie-break, filter or
    corpus moves it."""
    row = rv.score(rv.bm25_search(corpus.verses), corpus, questions)
    assert (row["hit@5"], row["questions"]) == (3, 50)
    assert row["hit@5"] <= row["hit@8"] <= row["hit@15"]


def test_diverse_keeps_two_per_chapter_then_fills_the_gap(corpus: Corpus) -> None:
    varied = ["2.1", "2.2", "2.3", "3.1", "4.1", "5.1"]
    assert rv.diverse(corpus, varied) == ["2.1", "2.2", "3.1", "4.1", "5.1"]
    one_chapter = ["2.1", "2.2", "2.3", "2.4", "3.1", "2.5"]
    assert rv.diverse(corpus, one_chapter) == ["2.1", "2.2", "2.3", "2.4", "3.1"]


def test_exact_search_ranks_by_cosine_not_by_length() -> None:
    search = ExactSearch([[10.0, 0.0], [1.0, 1.0], [0.0, 3.0], [2.0, 2.0]])
    # [1, 1] and [2, 2] point the same way: a tie, kept in stored order.
    assert search.nearest([1.0, 1.1], 4) == [1, 3, 2, 0]
    assert search.nearest([1.0, 0.0], 1) == [0]


def test_bge_search_embeds_the_corpus_once_and_each_question_once(corpus: Corpus) -> None:
    calls: list[int] = []

    def fake_embed(texts: list[str]) -> list[list[float]]:
        calls.append(len(texts))
        return [[1.0, 0.0] if "sacrifice" in t else [0.0, 1.0] for t in texts]

    search = rv.bge_search(corpus.verses, fake_embed)
    found = search("sacrifice")
    search("anything else")

    assert calls == [701, 1, 1]
    first = corpus.get(found[0])
    assert first is not None and "sacrifice" in first.translation
    assert len(found) == rv.DEPTH
