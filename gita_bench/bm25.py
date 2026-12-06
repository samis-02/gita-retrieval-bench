"""Okapi BM25, a keyword search.

A verse scores higher the more of the query's words it holds, the rarer those words are
across the corpus, and the shorter the verse. tests/test_retrieval_eval.py pins it at 3 of the
50 test questions, the number scripts/retrieval_eval.py measures for BM25 over translations.
"""

import math
import re
from collections import Counter

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers herself him himself his how i if in into is it
    its itself just me more most my myself no nor not now of off on once only or other our ours
    ourselves out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up very was we were
    what when where which while who whom why will with would you your yours yourself yourselves
    o thou thee thy thine ye""".split()
)
_WORD = re.compile(r"[a-z]+")
_SUFFIXES = ("ingly", "edly", "ness", "ment", "ing", "ies", "ied", "ed", "es", "ly", "s")


def stem(word: str) -> str:
    """A light suffix stripper, not a full stemmer: "worries" meets "worry", "fruits" "fruit"."""
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            base = word[: -len(suffix)]
            return base + "y" if suffix in ("ies", "ied") else base
    return word


def tokens(text: str) -> list[str]:
    """Lower-case ASCII words, stopwords dropped, each stemmed."""
    return [stem(word) for word in _WORD.findall(text.lower()) if word not in STOPWORDS]


class Bm25:
    """BM25 over tokenized documents, with Lucene's defaults, k1 = 1.2 and b = 0.75."""

    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.term_freqs = [Counter(doc) for doc in docs]
        self.lengths = [len(doc) for doc in docs]
        self.avg_length = sum(self.lengths) / len(docs)
        doc_freq: Counter[str] = Counter()
        for doc in docs:
            doc_freq.update(set(doc))
        n = len(docs)
        self.idf = {term: math.log(1 + (n - d + 0.5) / (d + 0.5)) for term, d in doc_freq.items()}

    def scores(self, query: list[str]) -> list[float]:
        """One score per document, in document order."""
        out = []
        for freqs, length in zip(self.term_freqs, self.lengths, strict=True):
            score = 0.0
            for term in query:
                f = freqs.get(term, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * length / self.avg_length)
                    score += self.idf[term] * f * (self.k1 + 1) / norm
            out.append(score)
        return out
