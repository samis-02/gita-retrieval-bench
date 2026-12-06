"""scripts/besant_corpus.py: Wikisource's page markup in, verses out."""

import pytest

from scripts.besant_corpus import verses

HEADER = (
    '<noinclude><pagequality level="3" user="x" />'
    "{{RunningHeader||SECOND DISCOURSE.|31}}</noinclude>"
)
PAGE_ONE = (
    HEADER
    + """{{block center|{{larger block|{{lang block|sa|
{{c|सञ्जय उवाच ।}}

तं तथा कृपयाविष्टमश्रुपूर्णाकुलेक्षणम् ।

विषीदन्तमिदं वाक्यमुवाच मधुसूदनः ॥ १ ॥
}} }} }}

{{c|Sanjaya said:}}

To him thus with pity overcome, with smarting brimming eyes, despondent,
Madhusûdana<ref name="m">Slayer of Madhu.</ref> spake these words: {{float right|{{larger|(1)}}}}
{{-}}
{{dhr}}

{{block center/s}}{{larger block/s}}{{lang block|sa|
कुतस्त्वा कश्मलमिदं विषमे समुपस्थितम् ।
}}<noinclude>{{rule}}
{{smallrefs}}</noinclude>"""
)
PAGE_TWO = (
    HEADER
    + """{{lang block|sa|
अनार्यजुष्टमस्वर्ग्यमकीर्तिकरमर्जुन ॥ २ ॥
}}{{larger block/e}}{{block center/e}}

Whence hath this dejection befallen thee in this perilous strait, ignoble,
heaven-closing,<ref name="m" /> infamous, O {{SIC|Arjun{{gap|1em}}|Arjuna}}?
{{float right|{{larger|(2)}}}}

{{center|{{lang block|sa|इति श्रीमद्भगवद्गीतासूपनिषत्सु}}}}
{{fine block|Thus in the glorious Upanishads...}}"""
)


def chapter(*pages: str) -> dict[str, object]:
    return {
        "chapters": {"2": [28, 27 + len(pages)]},
        "pages": {str(28 + i): {"text": text} for i, text in enumerate(pages)},
    }


def test_a_chapter_becomes_verses_without_footnotes_headers_or_the_colophon() -> None:
    rows, sics, _ = verses(chapter(PAGE_ONE, PAGE_TWO), mistyped=set())

    assert rows == [
        {
            "chapter": 2,
            "verse": 1,
            "sanskrit": "सञ्जय उवाच । तं तथा कृपयाविष्टमश्रुपूर्णाकुलेक्षणम् । "
            "विषीदन्तमिदं वाक्यमुवाच मधुसूदनः ॥ १ ॥",
            "translation": "Sanjaya said: To him thus with pity overcome, with smarting brimming "
            "eyes, despondent, Madhusûdana spake these words:",
        },
        {
            "chapter": 2,
            "verse": 2,
            "sanskrit": "कुतस्त्वा कश्मलमिदं विषमे समुपस्थितम् । अनार्यजुष्टमस्वर्ग्यमकीर्तिकरमर्जुन ॥ २ ॥",
            "translation": "Whence hath this dejection befallen thee in this perilous strait, "
            "ignoble, heaven-closing, infamous, O Arjuna?",
        },
    ]
    assert sics == [{"printed": "Arjun", "corrected": "Arjuna"}]


def test_a_word_a_page_break_cut_at_its_hyphen_is_mended() -> None:
    verse_one = PAGE_ONE[: PAGE_ONE.index("{{block center/s}}")]
    one = verse_one.replace("spake these words: {{float right|{{larger|(1)}}}}", "spake these de-")
    two = HEADER + "jected words: {{float right|{{larger|(1)}}}}"

    rows, _, breaks = verses(chapter(one, two), mistyped=set())

    assert rows[0]["translation"].endswith("spake these dejected words:")
    assert breaks == ["de-jected"]


def test_an_english_number_that_disagrees_with_the_sanskrit_stops_the_build() -> None:
    wrong = PAGE_TWO.replace("{{larger|(2)}}", "{{larger|(3)}}")

    with pytest.raises(ValueError, match=r"\(2, 2, 3\)"):
        verses(chapter(PAGE_ONE, wrong), mistyped=set())
    rows, _, _ = verses(chapter(PAGE_ONE, wrong), mistyped={(2, 2, 3)})
    assert rows[1]["verse"] == 2


def test_a_word_wikisource_typed_wrong_is_set_to_the_scan_and_must_still_be_there() -> None:
    typo = {(2, 1): ("Madhusûdana", "Madhusudana")}

    rows, _, _ = verses(chapter(PAGE_ONE, PAGE_TWO), mistyped=set(), typos=typo)

    assert "Madhusudana spake" in rows[0]["translation"]
    with pytest.raises(ValueError, match=r"2\.2: 'Krishna' is not in the text"):
        verses(chapter(PAGE_ONE, PAGE_TWO), mistyped=set(), typos={(2, 2): ("Krishna", "x")})


def test_markup_the_builder_does_not_know_stops_the_build() -> None:
    with pytest.raises(ValueError, match="unknown template 'hws'"):
        verses(chapter(PAGE_ONE.replace("spake", "{{hws|spa|spake}}"), PAGE_TWO), mistyped=set())
