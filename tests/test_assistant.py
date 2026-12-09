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