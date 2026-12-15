"""Translate a question into English before searching, without letting the LLM answer it.

The passages are English Wikipedia. A question in French finds them badly:
keywords can't match "ailier" with "winger", and the embeddings only half
do. Asking the LLM to translate first helps, but the evaluation showed a
trap. Asked to rewrite "Quel défenseur a égalisé à la 93e minute… ?", the
LLM wrote "Sergio Ramos 93rd minute…", answering from memory and handing
the search its own guess, right or wrong.

So the LLM is only asked to translate, and its translation is checked
against the names of every player with a page. A name that is in the
translation but not in the question is a guess, and then the question is
searched as it was asked.
"""

import re

import duckdb
from openai import OpenAI

from football_ai.wiki import bare_title, words

INSTRUCTIONS = """Translate the user's question into English, word for word.
Only translate: do not answer the question, do not add any name, place, date \
or detail, and do not explain. If the question is already in English, return \
it unchanged. Answer with the translation only."""

# A surname shorter than this ("Alex", "Pepe") is too often an ordinary word
MIN_SURNAME = 4


def player_names(con: duckdb.DuckDBPyConnection) -> set[str]:
    """Every name a translation could slip in: full page titles and surnames.

    "Sergio Ramos" and "Ramos" both count, since a guess may use either.
    """
    titles = [row[0] for row in con.sql("SELECT DISTINCT title FROM player_pages").fetchall()]
    names = set()
    for title in titles:
        name = bare_title(title)
        names.add(name)
        parts = name.split()
        if len(parts) > 1 and len(parts[-1]) >= MIN_SURNAME:
            names.add(parts[-1])
    return names


def leaked_names(question: str, translation: str, names: set[str]) -> list[str]:
    """Player names in the translation that the question never mentioned.

    Names are matched with their capital letters, so the surname Young
    doesn't fire on "a young striker". The question is compared without
    case or accents, so "Thierry Henry" asked in French is not a leak.
    """
    asked = f" {' '.join(words(question))} "
    return sorted(
        name for name in names
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", translation)
        and f" {' '.join(words(name))} " not in asked
    )


def translate_question(client: OpenAI, model: str, question: str,
                       names: set[str]) -> str:
    """The question in English, or as it was asked if the translation adds a name."""
    english = raw_translation(client, model, question)
    if leaked_names(question, english, names):
        return question
    return english


def raw_translation(client: OpenAI, model: str, question: str) -> str:
    """What the LLM gives back, before any check."""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": INSTRUCTIONS},
                  {"role": "user", "content": question}],
        temperature=0,
        reasoning_effort="low",
    )
    return response.choices[0].message.content.strip().strip('"')