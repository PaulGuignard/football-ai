"""Tests for scoring the search, for keyword search and for merging rankings."""

from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

from football_ai.assistant import rewrite_question
from football_ai.evaluation import first_hit, summarize
from football_ai.retrieval import KeywordIndex, fuse, passages_by_id


def test_the_first_good_page_gives_the_rank():
    """Ranks count from 1, and no good page gives no rank."""
    titles = ["Petr Čech", "Riyad Mahrez", "Riyad Mahrez", "Mesut Özil"]
    assert first_hit(titles, ["Mesut Özil", "Riyad Mahrez"]) == 2
    assert first_hit(titles, ["Lionel Messi"]) is None


def test_hit_rate_and_reciprocal_rank_by_group():
    """Two questions: one found first, one found too late for the hit rate."""
    results = pd.DataFrame({
        "method": ["meaning", "meaning"],
        "id": [1, 2],
        "kind": ["profile", "fact"],
        "language": ["en", "fr"],
        "rank": [1, 8],
    })
    table = summarize(results, k=5)
    assert table.loc["meaning", "hit@5 all"] == 0.5
    assert table.loc["meaning", "hit@5 profile"] == 1.0
    assert table.loc["meaning", "hit@5 fr"] == 0.0
    assert table.loc["meaning", "MRR all"] == pytest.approx((1 + 1 / 8) / 2)


def test_a_question_with_no_good_page_counts_zero():
    """A missing rank is a miss, not an error."""
    results = pd.DataFrame({"method": ["keywords"], "id": [1], "kind": ["fact"],
                            "language": ["en"], "rank": [None]})
    table = summarize(results)
    assert table.loc["keywords", "hit@5 all"] == 0.0
    assert table.loc["keywords", "MRR all"] == 0.0


def test_keywords_find_the_exact_word():
    """A rare word like a nickname puts its passage first, accents or not."""
    index = KeywordIndex([10, 11, 12], [
        "Fernando Torres is a Spanish striker nicknamed El Niño",
        "Sergio Ramos is a Spanish defender",
        "Gareth Bale is a Welsh winger",
    ])
    assert index.ranking("Which striker is nicknamed El Nino?")[0] == 10
    assert 12 not in index.ranking("Spanish defender")


def test_fusion_rewards_passages_high_in_both_lists():
    """Second in both lists beats first in one list only."""
    assert fuse([[1, 2, 3], [4, 2, 5]])[0] == 2


def test_passages_come_back_in_the_order_asked():
    """The database returns rows in any order; the ranking must survive."""
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE player_chunks AS
        SELECT * FROM (VALUES (1, 'A', 's', 't', 'u'), (2, 'B', 's', 't', 'u'),
                              (3, 'C', 's', 't', 'u')) AS t(chunk_id, title, section, text, url)
    """)
    assert list(passages_by_id(con, [3, 1])["title"]) == ["C", "A"]
    assert passages_by_id(con, []).empty


def test_a_rewritten_question_loses_its_quotes():
    """The LLM sometimes wraps the query in quotes, which would become search words."""
    message = SimpleNamespace(content='"goalkeeper penalty saves"')
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **_: SimpleNamespace(choices=[SimpleNamespace(message=message)]))))
    assert rewrite_question(client, "m", "un gardien qui arrête les penaltys") == (
        "goalkeeper penalty saves")