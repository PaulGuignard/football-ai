"""Cut the players' Wikipedia pages into short passages for the search.

A question is compared with passages, not whole pages: Neymar's page is
17,000 words and the answer is usually in one paragraph of it. Each passage
stays inside one section of the page and keeps that section's name, so a
passage from "Style of play" can be told apart from one about transfers.
"""

import re

MAX_WORDS = 200
# A last piece shorter than this joins the passage before it
MIN_WORDS = 50

# Wikipedia's plain text marks headings as "== Club career ==" or "=== Barcelona ==="
HEADING = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")

# Lists of links and sources, nothing to answer a question with
SKIPPED_SECTIONS = {
    "references", "external links", "see also", "notes", "further reading",
    "bibliography", "footnotes", "sources", "citations",
}


def count_words(text: str) -> int:
    """Number of words, the unit for passage sizes."""
    return len(text.split())


def split_sections(text: str) -> list[tuple[str, str]]:
    """The page as (section, text) pairs, in page order.

    Nested headings give a path such as "Club career > Barcelona". The text
    before the first heading is the "Introduction". Empty sections and the
    reference lists at the end are left out.
    """
    sections = []
    path: list[str] = []
    lines: list[str] = []

    def keep() -> None:
        body = "\n".join(lines).strip()
        top = path[0].lower() if path else ""
        if body and top not in SKIPPED_SECTIONS:
            sections.append((" > ".join(path) or "Introduction", body))

    for line in text.splitlines():
        heading = HEADING.match(line)
        if heading:
            keep()
            lines = []
            level = len(heading.group(1)) - 2
            path = path[:level] + [heading.group(2)]
        else:
            lines.append(line)
    keep()
    return sections


def pieces(body: str, max_words: int = MAX_WORDS) -> list[str]:
    """Paragraphs, with the ones too long for a passage cut into sentences."""
    result = []
    for paragraph in (p.strip() for p in body.split("\n")):
        if not paragraph:
            continue
        if count_words(paragraph) <= max_words:
            result.append(paragraph)
        else:
            result.extend(re.split(r"(?<=[.!?])\s+", paragraph))
    return result


def chunk_section(body: str, max_words: int = MAX_WORDS,
                  min_words: int = MIN_WORDS) -> list[str]:
    """Passages of up to max_words, made of whole paragraphs or sentences."""
    passages: list[list[str]] = []
    size = 0
    for piece in pieces(body, max_words):
        words = count_words(piece)
        if passages and size + words <= max_words:
            passages[-1].append(piece)
            size += words
        else:
            passages.append([piece])
            size = words
    # A few words left at the end are worth more with the passage before them
    if len(passages) > 1 and count_words(" ".join(passages[-1])) < min_words:
        last = passages.pop()
        passages[-1] += last
    return ["\n".join(p) for p in passages]


def chunk_page(title: str, text: str, max_words: int = MAX_WORDS) -> list[dict]:
    """All the passages of one page, numbered in page order."""
    passages = []
    for section, body in split_sections(text):
        for passage in chunk_section(body, max_words):
            passages.append({"title": title, "section": section,
                             "position": len(passages), "text": passage})
    return passages