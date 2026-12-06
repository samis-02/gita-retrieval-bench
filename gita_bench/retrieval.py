"""The diversity filter: from the best-first candidates, keep a few, at most two a chapter."""

from collections.abc import Sequence

from .corpus import Verse


def select_diverse(candidates: Sequence[Verse], *, limit: int, max_per_chapter: int) -> list[Verse]:
    """Pick ``limit`` candidates, walking them best first.

    At most ``max_per_chapter`` come from any chapter, since neighbouring verses tend to say the
    same thing. If the cap leaves fewer than ``limit``, the best leftovers fill the gap. The
    result keeps the best-first order.
    """
    per_chapter: dict[int, int] = {}
    chosen: list[int] = []
    for index, candidate in enumerate(candidates):
        if len(chosen) == limit:
            break
        count = per_chapter.get(candidate.chapter, 0)
        if count < max_per_chapter:
            chosen.append(index)
            per_chapter[candidate.chapter] = count + 1

    if len(chosen) < limit:
        leftovers = [index for index in range(len(candidates)) if index not in chosen]
        chosen.extend(leftovers[: limit - len(chosen)])

    return [candidates[index] for index in sorted(chosen)]
