"""The 701 verses, loaded from resources/gita_besant_1922.jsonl, with lookup by reference."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Self


@dataclass(frozen=True)
class Verse:
    """One verse of the Gītā."""

    chapter: int
    verse: int
    sanskrit: str
    translation: str

    @property
    def ref(self) -> str:
        """The reference, "chapter.verse", like "2.47"."""
        return f"{self.chapter}.{self.verse}"


class Corpus:
    """Every verse, in file order, with lookup by reference."""

    def __init__(self, verses: list[Verse]) -> None:
        self.verses = verses
        self._by_ref = {verse.ref: verse for verse in verses}

    def get(self, ref: str) -> Verse | None:
        """The verse at "chapter.verse", or None if the corpus has no such verse."""
        return self._by_ref.get(ref)

    def __contains__(self, ref: object) -> bool:
        return ref in self._by_ref

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read the JSONL file: one verse per line, blank lines skipped."""
        verses = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            verses.append(
                Verse(
                    chapter=int(row["chapter"]),
                    verse=int(row["verse"]),
                    sanskrit=row.get("sanskrit", "").strip(),
                    translation=row.get("translation", "").strip(),
                )
            )
        return cls(verses)
