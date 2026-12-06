"""Build the corpus from Wikisource's transcription of Besant's Bhagavad-Gita (Natesan, 1922).

The text is Annie Besant's translation with its Devanagari, from Natesan's 4th edition (1922),
verse text only, no footnotes: public domain, as the provenance file's licence_reasoning says.
Wikisource transcribes the book page by page from the scan on Wikimedia Commons; this script
downloads those pages and cuts them into verses.

Usage:
    uv run python scripts/besant_corpus.py DIR

DIR caches the downloaded pages (DIR/pages.json), so a second run reads the cache instead of
the network. Writes resources/gita_besant_1922.jsonl, one verse per line with chapter, verse,
sanskrit and translation, and resources/gita_besant_1922.provenance.json, which records the
source, the licence reasoning, the scan and every page's Wikisource revision.
"""

import hashlib
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_FILE = REPO_ROOT / "resources" / "gita_besant_1922.jsonl"
PROVENANCE_FILE = REPO_ROOT / "resources" / "gita_besant_1922.provenance.json"

API = "https://en.wikisource.org/w/api.php"
WORK = "Bhagavad-Gita (Besant 4th)"
SCAN = "Bhagavad Gita - Annie Besant 4th edition.djvu"
AGENT = "gita-retrieval-bench-corpus-builder/1.0"
CHAPTERS = 18


def api(params: dict[str, str]) -> dict[str, Any]:
    """One API call. A 429 Too Many Requests waits as long as its Retry-After says, then retries."""
    query = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": AGENT})  # noqa: S310
    for _ in range(10):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 (https)
                reply: dict[str, Any] = json.load(response)
                return reply
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            time.sleep(int(error.headers.get("Retry-After", "10")) + 1)
    raise RuntimeError("Wikisource kept answering 429 Too Many Requests")


def revisions(titles: list[str]) -> list[dict[str, Any]]:
    """The latest revision of each page, at most 50 titles, the API's limit."""
    reply = api(
        {
            "action": "query",
            "prop": "revisions|proofread",
            "rvprop": "content|ids|timestamp",
            "rvslots": "main",
            "titles": "|".join(titles),
        }
    )
    pages: list[dict[str, Any]] = reply["query"]["pages"]
    return pages


def fetch(cache: Path) -> dict[str, Any]:
    """Every chapter page's page range, and every scan page's text, revision and quality."""
    if cache.exists():
        cached: dict[str, Any] = json.loads(cache.read_text(encoding="utf-8"))
        return cached
    chapters = {}
    for page in revisions([f"{WORK}/Discourse {n}" for n in range(1, CHAPTERS + 1)]):
        chapter = int(page["title"].rsplit(" ", 1)[1])
        match = re.search(r"from=(\d+) to=(\d+)", page["revisions"][0]["slots"]["main"]["content"])
        need(match, f"no page range in Discourse {chapter}")
        chapters[str(chapter)] = [int(match[1]), int(match[2])] if match else []  # as JSON has it
    numbers = sorted({n for first, last in chapters.values() for n in range(first, last + 1)})
    pages = {}
    for start in range(0, len(numbers), 50):
        for page in revisions([f"Page:{SCAN}/{n}" for n in numbers[start : start + 50]]):
            revision = page["revisions"][0]
            pages[page["title"].rsplit("/", 1)[1]] = {
                "revid": revision["revid"],
                "timestamp": revision["timestamp"],
                "quality": page["proofread"]["quality_text"],
                "text": revision["slots"]["main"]["content"],
            }
    data = {"retrieved": datetime.now(UTC).date().isoformat(), "chapters": chapters, "pages": pages}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


# Markers the template expander leaves in the text: a Sanskrit block, a verse's end, a page break.
SA_OPEN, SA_CLOSE, VERSE_END, PAGE = "\x01", "\x02", "\x03", "\x05"

# Templates that only lay out the page, and those whose first argument is the text itself.
LAYOUT = {
    "-", "dhr", "nop", "parabr", "rule", "gap", "custom rule", "smallrefs",
    "block center/s", "block center/e", "larger block/s", "larger block/e",
}  # fmt: skip
WRAPPERS = {
    "c", "center", "block center", "larger", "larger block", "fine block", "xxx-larger",
    "sc", "small-caps", "sp", "red",
}  # fmt: skip

# Wikisource's corrections we don't take, because the print is right: निबध्यते is the
# standard reading of 4.22, and "divers" is Besant's archaic word for "various" (1.9).
KEEP_PRINTED = {("निबध्यते", "निबद्ध्यते"), ("divers", "diverse")}

# English verse numbers Wikisource mistyped, (chapter, verse, typed): the scan prints the
# verse's own number, as its Sanskrit does.
MISTYPED_NUMBERS = {(17, 19, 20), (18, 14, 15)}

# Words Wikisource typed differently from the scan, found by the scan check below:
# (chapter, verse): (as typed, as printed). The build stops once Wikisource fixes one.
TYPOS = {(15, 8): ("गृहित्वैतानि", "गृहीत्वैतानि")}

# The Commons file's SHA-1, as Commons reports it.
SCAN_SHA1 = "2cee7a3dc767a8c6ad944c22f0151ff5cad42df2"

# How every verse was checked against the scan.
SCAN_CHECK = (
    "2026-12-06: every verse's letters aligned with two OCRs of each scan page (Tesseract and "
    "Google, through ocr.wmcloud.org) and, for the Sanskrit, an independent digital text. A "
    "letter counted as checked when it sat in a run of 3 or more that some source matched. "
    "The 84 runs no source matched, in 78 verses, were each looked up in the OCR text and the "
    "page markup, and 6 pages on the scan image: 4 are the misprint corrections listed below; the "
    "rest are letters both OCRs misread on worn type, the press's spellings (the ddhya "
    "ligature in 11.34) or an invisible joiner (U+200C, 13.22 and 18.15), and 1 was "
    "Wikisource's typo, fixed as typos_fixed lists."
)


def closing(text: str, start: int) -> int:
    """The index just past the "}}" that closes the template opening at ``start``."""
    depth, i = 0, start
    while i < len(text):
        if text.startswith("{{", i):
            depth, i = depth + 1, i + 2
        elif text.startswith("}}", i):
            depth, i = depth - 1, i + 2
            if depth == 0:
                return i
        else:
            i += 1
    raise ValueError(f"unclosed template at {text[start : start + 40]!r}")


def arguments(inner: str) -> list[str]:
    """Split a template's inside on the "|" characters outside nested templates."""
    parts, depth, last, i = [], 0, 0, 0
    while i < len(inner):
        if inner.startswith(("{{", "}}"), i):
            depth += 1 if inner[i] == "{" else -1
            i += 2
            continue
        if inner[i] == "|" and depth == 0:
            parts.append(inner[last:i])
            last = i + 1
        i += 1
    return [*parts, inner[last:]]


def expand(text: str, sics: list[dict[str, str]]) -> str:
    """Replace every template by the text it prints, leaving the markers above."""
    out, i = [], 0
    while (start := text.find("{{", i)) >= 0:
        end = closing(text, start)
        out += [text[i:start], render(text[start + 2 : end - 2], sics)]
        i = end
    return "".join([*out, text[i:]])


def need(condition: object, problem: str) -> None:
    """Stop the build on text the parser doesn't understand, rather than write a wrong verse."""
    if not condition:
        raise ValueError(problem)


def render(inner: str, sics: list[dict[str, str]]) -> str:
    name, *args = arguments(inner)
    name = name.strip().lower()
    args = [arg for arg in args if not re.match(r"\s*[\w-]+\s*=", arg)]  # drop width=350px
    if name == "float right":  # the verse number at the end of each English verse: "(33)"
        number = re.search(r"(\d+)\)", inner)  # one page has "32)", its "(" lost
        need(number, f"no verse number in {inner!r}")
        return f"{VERSE_END}{number[1] if number else ''}{VERSE_END}"
    if name in ("lang block", "lang") and args[0] == "sa":
        return SA_OPEN + expand(args[1], sics) + SA_CLOSE
    if name == "sic":  # a misprint in the book, and Wikisource's correction: print the correction
        printed, corrected = (args + args)[:2]
        if (printed, corrected) in KEEP_PRINTED:
            return printed
        if printed != corrected:
            sics.append({"printed": clean(expand(printed, [])), "corrected": corrected})
        return expand(corrected, sics)
    if name in LAYOUT:
        return " "
    if name in WRAPPERS:
        return expand(args[0], sics)
    raise ValueError(f"unknown template {name!r}")


def clean(text: str) -> str:
    text = re.sub(r"'''?|</?poem>", "", text)
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)  # a link prints its label
    text = re.sub(r"<br\s*/?>", " ", text)
    return " ".join(html.unescape(text).split())


def chapter_text(data: dict[str, Any], chapter: int) -> str:
    """The chapter's pages joined, without page headers, footers or footnotes."""
    first, last = data["chapters"][str(chapter)]
    bodies = []
    for n in range(first, last + 1):
        body = re.sub(r"<noinclude>.*?</noinclude>", "", data["pages"][str(n)]["text"], flags=re.S)
        body = re.sub(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", "", body, flags=re.S)
        bodies.append(body.strip())
    return PAGE.join(bodies)


def join_pages(text: str, breaks: list[str]) -> str:
    """Mend the words a page break cut at a hyphen, then make the other breaks spaces. Each
    mended word is listed: the six in the book are all line-end hyphens, not compounds."""

    def mend(match: re.Match[str]) -> str:
        breaks.append(f"{match[1]}-{match[2]}")
        return match[1] + match[2]

    text = re.sub(rf"(\w+)-\s*{PAGE}\s*(\w+)", mend, text)
    return text.replace(PAGE, " ")


DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
VERSE_NUMBER = re.compile(r"॥\s*(\S+)\s*॥$")  # the Sanskrit ends "॥ ४७ ॥"


def verses(
    data: dict[str, Any],
    mistyped: set[tuple[int, int, int]] = MISTYPED_NUMBERS,
    typos: dict[tuple[int, int], tuple[str, str]] = TYPOS,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[str]]:
    """Every verse in book order, the misprints corrected, and the words mended at page breaks."""
    rows: list[dict[str, Any]] = []
    sics: list[dict[str, str]] = []
    breaks: list[str] = []
    misnumbered = set()
    for chapter in sorted(map(int, data["chapters"])):
        text = join_pages(expand(chapter_text(data, chapter), sics), breaks)
        pieces = text.split(VERSE_END)
        # pieces alternate: text before a verse's number, the number, ...; the colophon is last
        for before, number in zip(pieces[0:-1:2], pieces[1::2], strict=True):
            sanskrit = [clean(s) for s in re.findall(f"{SA_OPEN}(.*?){SA_CLOSE}", before, re.S)]
            sanskrit = [s for s in sanskrit if s != "ॐ"]  # the book's invocation, before 1.1
            english = clean(before.rsplit(SA_CLOSE, 1)[-1])
            need(sanskrit and english, f"{chapter} ({number}): missing Sanskrit or English")
            sa = " ".join(sanskrit)
            printed = VERSE_NUMBER.search(sa)
            need(printed, f"{chapter} ({number}): the Sanskrit ends without its number")
            # The Sanskrit's number is the verse's; the English's must agree, or be a known typo
            verse = int(printed[1].translate(DEVANAGARI_DIGITS)) if printed else 0
            if int(number) != verse:
                misnumbered.add((chapter, verse, int(number)))
            need(not re.search(r"[{}<>|\x00-\x1f]", english + sa), f"{chapter}.{verse}: markup")
            if (chapter, verse) in typos:
                typed, scan = typos[chapter, verse]
                found = typed in sa or typed in english
                need(found, f"{chapter}.{verse}: {typed!r} is not in the text")
                sa, english = sa.replace(typed, scan), english.replace(typed, scan)
            rows.append(
                {"chapter": chapter, "verse": verse, "sanskrit": sa, "translation": english}
            )
        numbers = [row["verse"] for row in rows if row["chapter"] == chapter]
        need(numbers == list(range(1, len(numbers) + 1)), f"chapter {chapter}: {numbers}")
    need(misnumbered == mistyped, f"English numbers that disagree: {sorted(misnumbered)}")
    return rows, sics, breaks


def provenance(data: dict[str, Any], sics: list[dict[str, str]]) -> dict[str, Any]:
    """Where the text came from, why it is free to use, and what we changed."""
    pages = data["pages"]
    source = "".join(pages[n]["text"] for n in sorted(pages, key=int))
    return {
        "tradition": "Hindu",
        "title": "The Bhagavad-Gita, or The Lord's Song",
        "translator": "Annie Besant",
        "edition": "Fourth edition, October 1922, G. A. Natesan & Co., Madras",
        "year": 1922,
        "languages": {"sanskrit": "sa (Devanagari)", "translation": "en"},
        "licence": "Public domain in India, the US and the EU",
        "licence_reasoning": (
            "Translator died 1933; published 1922. India protects a work until 60 years after "
            "its author's death (to 1993), the EU until 70 (to 2003); the US protects nothing "
            "published before 1931. The verse text only, without Besant's footnotes, which "
            "others helped with. Her preface thanks Bhagavan Das (died 1958) for help with the "
            "third and fourth editions; were he held a co-author, the EU would protect the "
            "translation until the end of 2028."
        ),
        "source_url": "https://en.wikisource.org/wiki/Bhagavad-Gita_(Besant_4th)",
        "scan_url": "https://commons.wikimedia.org/wiki/File:Bhagavad_Gita_-_Annie_Besant_4th_edition.djvu",
        "scan_sha1": SCAN_SHA1,
        "retrieved": data["retrieved"],
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "source_sha256_of": "every page's wikitext below, joined in page order",
        "scan_check": SCAN_CHECK,
        "misprints_corrected": sics,
        "english_numbers_mistyped_on_wikisource": [
            {"verse": f"{c}.{v}", "typed": f"({p})"} for c, v, p in sorted(MISTYPED_NUMBERS)
        ],
        "typos_fixed": [
            {"verse": f"{c}.{v}", "typed": typed, "printed": printed}
            for (c, v), (typed, printed) in sorted(TYPOS.items())
        ],
        "pages": {
            n: {"revid": page["revid"], "quality": page["quality"]}
            for n, page in sorted(pages.items(), key=lambda item: int(item[0]))
        },
    }


if __name__ == "__main__":
    data = fetch(Path(sys.argv[1]) / "pages.json")
    rows, sics, breaks = verses(data)
    print(len(rows), "verses;", len(sics), "misprints corrected; mended at page breaks:", breaks)
    with CORPUS_FILE.open("w", encoding="utf-8") as out:
        out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    PROVENANCE_FILE.write_text(
        json.dumps(provenance(data, sics), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
