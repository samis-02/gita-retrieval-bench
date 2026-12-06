"""Exact nearest-neighbour search by cosine similarity, and a client for the embedding server.

With 701 verses a full scan is cheap: one question compares against every verse vector in a
few tens of milliseconds in plain Python, so no vector database or approximate index is needed,
and the ranking is exact.
"""

import math
import operator
from collections.abc import Callable, Sequence

import httpx

Embed = Callable[[list[str]], list[list[float]]]


def unit(vector: Sequence[float]) -> list[float]:
    """The vector scaled to length 1, so a dot product is the cosine similarity."""
    length = math.sqrt(sum(x * x for x in vector))
    return [x / length for x in vector]


class ExactSearch:
    """Cosine similarity of the query to every stored vector, best first."""

    def __init__(self, vectors: Sequence[Sequence[float]]) -> None:
        self._unit = [unit(vector) for vector in vectors]

    def nearest(self, query: Sequence[float], limit: int) -> list[int]:
        """Indexes of the ``limit`` closest vectors. Ties keep stored order."""
        q = unit(query)
        sims = [sum(map(operator.mul, q, vector)) for vector in self._unit]
        return sorted(range(len(sims)), key=lambda i: (-sims[i], i))[:limit]


def server_embedder(base_url: str, model: str, batch_size: int = 100) -> Embed:
    """Vectors from an OpenAI-compatible /embeddings endpoint, such as scripts/embed.sh's."""
    endpoint = base_url.rstrip("/") + "/embeddings"

    def embed(texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            reply = httpx.post(endpoint, json={"input": batch, "model": model}, timeout=120)
            reply.raise_for_status()
            data = sorted(reply.json()["data"], key=lambda item: item["index"])
            if len(data) != len(batch):
                raise ValueError(f"asked for {len(batch)} vectors, got {len(data)}")
            vectors.extend(item["embedding"] for item in data)
        return vectors

    return embed
