"""Tests for translating questions without letting the LLM slip in an answer."""

from types import SimpleNamespace

import duckdb

from football_ai.translation import leaked_names, player_names, translate_question

NAMES = {"Sergio Ramos", "Ramos", "Ashley Young", "Young", "Thomas Henry", "Henry", "Isco"}


def fake_llm(reply: str):
    """A client whose LLM always gives the same reply."""
    message = SimpleNamespace(content=reply)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **_: SimpleNamespace(choices=[SimpleNamespace(message=message)]))))


def test_full_titles_and_surnames_are_names():
    """A guess may use the full name or the surname; short surnames are left out."""
    con = duckdb.connect()
    con.execute("""CREATE TABLE player_pages AS SELECT * FROM (VALUES
        ('Sergio Ramos'), ('Pedro (footballer, born 1987)'), ('Dani Alves'))
        AS t(title)""")
    assert player_names(con) == {"Sergio Ramos", "Ramos", "Pedro", "Dani Alves", "Alves"}


def test_a_name_the_question_never_gave_is_a_leak():
    """The trap the evaluation found: the answer written into the search."""
    question = "Quel défenseur a égalisé à la 93e minute de la finale 2014 ?"
    translation = "Sergio Ramos defender equaliser 93rd minute 2014 final"
    assert leaked_names(question, translation, NAMES) == ["Ramos", "Sergio Ramos"]


def test_a_name_in_the_question_is_not_a_leak():
    """Thierry Henry asked in French and kept in the translation is fine."""
    question = "Quel attaquant a battu le record de Thierry Henry ?"
    assert leaked_names(question, "Which striker broke Thierry Henry's record?", NAMES) == []


def test_ordinary_words_are_not_names():
    """"young" in lower case is not Ashley Young."""
    assert leaked_names("un jeune attaquant", "a young striker", NAMES) == []


def test_a_clean_translation_is_searched():
    """Nothing added: the English question goes to the search, quotes removed."""
    client = fake_llm('"fast winger who dribbles a lot"')
    assert translate_question(client, "m", "un ailier rapide qui dribble beaucoup",
                              NAMES) == "fast winger who dribbles a lot"


def test_a_translation_with_a_guess_falls_back_to_the_question():
    """Better a French question than an English one carrying a guess."""
    question = "Quel défenseur a égalisé en finale 2014 ?"
    client = fake_llm("Sergio Ramos equaliser 2014 final")
    assert translate_question(client, "m", question, NAMES) == question