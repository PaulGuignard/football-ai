"""Tests for the passage search, with small made-up vectors instead of the model."""

import duckdb
import numpy as np

from football_ai.retrieval import passage_text, search


def test_the_closest_passages_come_first():
    """Cosine similarity ranks the passage pointing the same way as the question."""
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE player_chunks AS
        SELECT * FROM (VALUES
            ('Riyad Mahrez', 'Style of play', 'a winger', 'u1', [1.0, 0.0, 0.0]::FLOAT[3]),
            ('Petr Čech', 'Style of play', 'a keeper', 'u2', [0.0, 1.0, 0.0]::FLOAT[3]),
            ('Mesut Özil', 'Style of play', 'a playmaker', 'u3', [0.8, 0.6, 0.0]::FLOAT[3])
        ) AS t(title, section, text, url, embedding)
    """)
    found = search(con, np.array([1.0, 0.1, 0.0], dtype=np.float32), k=2)
    assert list(found["title"]) == ["Riyad Mahrez", "Mesut Özil"]
    assert found["score"].is_monotonic_decreasing


def test_passages_carry_the_player_name():
    """A passage that only says "he" still says whose page it comes from."""
    text = passage_text("Riyad Mahrez", "Style of play", "He is quick.")
    assert text == "passage: Riyad Mahrez. Style of play. He is quick."