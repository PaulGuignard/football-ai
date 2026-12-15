"""Tests for the assistant, with a fake LLM and fake vectors instead of the real ones."""

from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

from football_ai.assistant import (
    ask,
    build_messages,
    format_passages,
    make_client,
    tidy,
)
from football_ai.retrieval import KeywordIndex

PASSAGES = pd.DataFrame({
    "title": ["Riyad Mahrez", "Mesut Özil"],
    "section": ["Style of play", "Introduction"],
    "text": ["A quick winger, known for his dribbling.", "A creative playmaker."],
})


def test_passages_are_numbered_from_one():
    """The numbers are the ones the answer cites."""
    assert format_passages(PASSAGES) == (
        "[1] Riyad Mahrez | Style of play\nA quick winger, known for his dribbling.\n\n"
        "[2] Mesut Özil | Introduction\nA creative playmaker."
    )


def test_the_rules_come_first_then_the_passages_and_the_question():
    """The system message holds the rules, the user message everything else."""
    messages = build_messages("Who dribbles?", PASSAGES)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "only the numbered passages" in messages[0]["content"]
    assert messages[1]["content"].endswith("Question: Who dribbles?")
    assert "[2] Mesut Özil" in messages[1]["content"]


def test_wide_brackets_become_plain_citations():
    """【1】 from gpt-oss reads as [1] like the list of sources."""
    assert tidy(" Dembélé won it【6】.\n") == "Dembélé won it[6]."


def test_line_numbers_in_citations_are_dropped():
    """[1†L1-L4] is gpt-oss pointing at lines of a web page: [1] is enough here."""
    assert tidy("It is Torres[1†L1-L4][2†L1-L3].") == "It is Torres[1][2]."
    assert tidy("It is Torres【1†L1-L4】.") == "It is Torres[1]."


def test_a_missing_key_says_where_to_put_it(monkeypatch):
    """No key at all should fail with a clear message, not a stack of HTTP errors."""
    monkeypatch.setattr("football_ai.assistant.load_dotenv", lambda: None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        make_client()


def test_the_llm_gets_the_passages_found_for_the_question():
    """The closest passage is the first one the LLM reads."""
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE player_chunks AS
        SELECT * FROM (VALUES
            ('Petr Čech', 'Style of play', 'A keeper.', 'u1', [0.0, 1.0]::FLOAT[2]),
            ('Riyad Mahrez', 'Style of play', 'A winger.', 'u2', [1.0, 0.0]::FLOAT[2])
        ) AS t(title, section, text, url, embedding)
    """)
    embedder = SimpleNamespace(encode=lambda text, **_: np.array([1.0, 0.0]))
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        message = SimpleNamespace(content=" Mahrez is a winger [1]. ")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    answer = ask("Who is a winger?", con, embedder, client, "some-model", k=2)

    assert answer.text == "Mahrez is a winger [1]."
    assert list(answer.passages["title"]) == ["Riyad Mahrez", "Petr Čech"]
    assert "[1] Riyad Mahrez" in sent["messages"][1]["content"]
    assert sent["model"] == "some-model"


def test_with_a_keyword_index_the_search_is_hybrid():
    """A nickname the vectors miss still reaches the LLM through the keywords."""
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE player_chunks AS
        SELECT * FROM (VALUES
            (0, 'Petr Čech', 'Style of play', 'A tall keeper.', 'u1', [1.0, 0.0]::FLOAT[2]),
            (1, 'Fernando Torres', 'Introduction', 'Nicknamed El Niño.', 'u2', [0.0, 1.0]::FLOAT[2]),
            (2, 'Gareth Bale', 'Introduction', 'A Welsh winger.', 'u3', [0.0, -1.0]::FLOAT[2])
        ) AS t(chunk_id, title, section, text, url, embedding)
    """)
    # BM25 needs a few passages: with two, a word found in one has no weight
    index = KeywordIndex([0, 1, 2], ["Petr Čech A tall keeper.",
                                     "Fernando Torres Nicknamed El Niño.",
                                     "Gareth Bale A Welsh winger."])
    embedder = SimpleNamespace(encode=lambda text, **_: np.array([1.0, 0.0]))
    message = SimpleNamespace(content="Torres [1].")
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **_: SimpleNamespace(choices=[SimpleNamespace(message=message)]))))

    answer = ask("Who is El Niño?", con, embedder, client, "m", index=index, k=2)
    assert set(answer.passages["title"]) == {"Petr Čech", "Fernando Torres"}
    assert answer.passages["title"].iloc[0] == "Fernando Torres"


def test_the_search_uses_the_translation_and_the_llm_the_question():
    """The search reads English, the LLM still gets the French question to answer in French."""
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE player_chunks AS
        SELECT * FROM (VALUES
            ('Riyad Mahrez', 'Style of play', 'A winger.', 'u1', [1.0, 0.0]::FLOAT[2])
        ) AS t(title, section, text, url, embedding)
    """)
    seen = []
    embedder = SimpleNamespace(encode=lambda text, **_: seen.append(text) or np.array([1.0, 0.0]))
    sent = []

    def create(**kwargs):
        sent.append(kwargs["messages"])
        reply = "fast winger" if len(sent) == 1 else "Mahrez [1]."
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    answer = ask("un ailier rapide", con, embedder, client, "m", names={"Mahrez"}, k=1)

    assert answer.searched == "fast winger"
    assert seen == ["query: fast winger"]
    assert sent[1][1]["content"].endswith("Question: un ailier rapide")