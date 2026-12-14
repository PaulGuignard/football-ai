"""Tests for cutting Wikipedia pages into passages."""

from football_ai.chunks import chunk_page, chunk_section, count_words, split_sections

PAGE = """Riyad Mahrez (born 21 February 1991) is an Algerian footballer.
He plays as a winger.


== Club career ==


=== Leicester City ===
Mahrez joined Leicester in 2014.

== Style of play ==
A quick and skilful winger, known for his dribbling.

== References ==
1. Some newspaper.

== External links ==
Riyad Mahrez at Soccerway
"""


def test_sections_keep_their_names_and_nesting():
    """The text before any heading is the introduction, nested headings make a path."""
    names = [name for name, _ in split_sections(PAGE)]
    assert names == ["Introduction", "Club career > Leicester City", "Style of play"]


def test_reference_lists_are_left_out():
    """Nothing in References or External links can answer a question."""
    text = " ".join(body for _, body in split_sections(PAGE))
    assert "newspaper" not in text
    assert "Soccerway" not in text


def test_short_paragraphs_share_a_passage():
    """Paragraphs are added to a passage until it would pass the limit."""
    body = "\n".join(["one two three four five"] * 6)
    assert chunk_section(body, max_words=12, min_words=0) == [
        "one two three four five\none two three four five",
    ] * 3


def test_a_long_paragraph_is_cut_at_sentences():
    """No passage is longer than the limit unless one sentence is."""
    paragraph = " ".join(["This sentence has exactly six words."] * 10)
    passages = chunk_section(paragraph, max_words=20, min_words=0)
    assert len(passages) == 4
    assert all(count_words(p) <= 20 for p in passages)


def test_a_short_last_piece_joins_the_passage_before():
    """Three words alone at the end of a section would be a poor passage."""
    body = "\n".join(["word " * 9, "word " * 9, "end of it"])
    passages = chunk_section(body, max_words=10, min_words=5)
    assert len(passages) == 2
    assert passages[-1].endswith("end of it")


def test_passages_are_numbered_in_page_order():
    """Every passage knows its page, its section and its place."""
    passages = chunk_page("Riyad Mahrez", PAGE)
    assert [p["position"] for p in passages] == [0, 1, 2]
    assert passages[2] == {"title": "Riyad Mahrez", "section": "Style of play",
                           "position": 2,
                           "text": "A quick and skilful winger, known for his dribbling."}


def test_a_page_with_no_headings_is_one_introduction():
    """The shortest pages are a sentence or two."""
    passages = chunk_page("Florent Chaigneau", "Florent Chaigneau is a French footballer.")
    assert [(p["section"], p["position"]) for p in passages] == [("Introduction", 0)]