"""Tests for matching players to their Wikipedia pages, without the network."""

from football_ai.wiki import (
    Wikipedia,
    clean_name,
    club_keywords,
    looks_like_the_player,
    name_tokens,
    owners_to_drop,
    search_queries,
    subject,
)

GUARIN = (
    "Fredy Alejandro Guarín Vásquez (born 30 June 1986) is a Colombian former "
    "professional footballer who played as a midfielder. He played for Porto and "
    "Inter Milan before moving to China."
)


def test_doubled_apostrophes_and_quote_marks_are_cleaned():
    """StatsBomb writes "N''Golo" and "N"Zogbia", Wikipedia "N'Golo" and "N'Zogbia"."""
    assert clean_name("N''Golo Kanté") == "N'Golo Kanté"
    assert clean_name('Charles N"Zogbia') == "Charles N'Zogbia"
    assert clean_name("Daniel Arnaud N''Di       ") == "Daniel Arnaud N'Di"


def test_accents_and_short_words_are_dropped_from_names():
    """"dos" stays, "da" goes, and accents don't matter."""
    assert name_tokens("Marcelo Vieira da Silva Júnior") == ["marcelo", "vieira", "silva", "junior"]
    assert name_tokens("Cristiano Ronaldo dos Santos Aveiro")[2] == "dos"


def test_club_keywords_skip_the_generic_words():
    """Only the words that point to one club are kept."""
    assert club_keywords("RC Deportivo La Coruña") == ["deportivo", "coruna"]
    assert club_keywords("Paris Saint-Germain") == ["paris", "germain"]
    assert club_keywords("West Ham United") == ["ham"]


def test_the_subject_keeps_every_name_of_the_player():
    """Birth names and "known as" names come before "is a"."""
    assert subject(GUARIN) == "Fredy Alejandro Guarín Vásquez (born 30 June 1986)"
    browning = ("Tyias Charles Browning (born 27 May 1994), also known as Jiang Guangtai, "
                "is a professional footballer who plays as a defender for Everton.")
    assert looks_like_the_player("Guangtai Jiang", ["Everton"], "Tyias Browning", browning)
    mikel = ("Mikel John Obi (born John Michael Nchekwube Obinna; 22 April 1987) is a "
             "Nigerian former footballer who played for Chelsea.")
    assert looks_like_the_player("John Michael Nchekwube Obinna", ["Chelsea"],
                                 "Mikel John Obi", mikel)


def test_searches_go_from_the_full_name_to_the_short_ones():
    """The father's surname, second to last, is the one people use."""
    assert search_queries("Fredy Alejandro Guarín Vásquez", "Inter Milan") == [
        "Fredy Alejandro Guarín Vásquez",
        "Fredy Vásquez inter",
        "Fredy Guarín inter",
    ]
    assert search_queries("Nabil Dirar", "AS Monaco") == ["Nabil Dirar", "Nabil Dirar monaco"]


def test_the_right_page_passes():
    """Footballer, name at the start, club in the text."""
    assert looks_like_the_player("Fredy Alejandro Guarín Vásquez", ["Inter Milan"],
                                 "Fredy Guarín", GUARIN)


def test_a_retired_player_who_coaches_now_passes():
    """Willy Caballero's page says "former goalkeeper", never "footballer"."""
    text = ("Wilfredo Daniel Caballero Lazcano (born 28 September 1981) is an Argentine "
            "football coach and former goalkeeper who is first-team coach for Manchester City.")
    assert looks_like_the_player("Wilfredo Daniel Caballero", ["Manchester City"],
                                 "Willy Caballero", text)


def test_an_american_soccer_player_passes():
    """Matt Miazga's page says "soccer player", never "footballer"."""
    text = ("Matthew Miazga (born 19 July 1995) is an American professional soccer player "
            "who plays as a centre-back. He joined Chelsea in 2016.")
    assert looks_like_the_player("Matt Miazga", ["Chelsea"], "Matt Miazga", text)


def test_a_recheck_without_the_infobox_skips_the_club():
    """Zambelli's saved text never names Empoli, but he passed with his infobox."""
    text = "Marco Zambelli (born 22 August 1985) is an Italian footballer who plays as a defender."
    assert looks_like_the_player("Marco Zambelli", ["Empoli"], "Marco Zambelli", text,
                                 check_club=False)


def test_a_teammate_named_early_in_a_short_page_fails():
    """Rémi Walter got Dorian Caddy's page, which names him in its second sentence."""
    text = ("Dorian Caddy (born 1993) is a French footballer who plays as a defender. "
            "He came through the youth ranks of Nice with Rémi Walter.")
    assert not looks_like_the_player("Rémi Walter", ["OGC Nice"], "Dorian Caddy", text)


def test_a_club_listed_only_in_the_infobox_counts():
    """Marco Zambelli's page is 83 words and never names Empoli outside the infobox."""
    text = "Marco Zambelli (born 22 August 1985) is an Italian footballer who plays as a defender."
    infobox = "{{Infobox football biography | clubs1 = [[Brescia Calcio|Brescia]] | clubs2 = [[Empoli F.C.|Empoli]] }}"
    assert not looks_like_the_player("Marco Zambelli", ["Empoli"], "Marco Zambelli", text)
    assert looks_like_the_player("Marco Zambelli", ["Empoli"], "Marco Zambelli", text, infobox)


def test_a_namesake_from_another_club_fails():
    """Same name but none of his clubs: probably someone else."""
    text = GUARIN.replace("Inter Milan", "Santa Fe")
    assert not looks_like_the_player("Fredy Alejandro Guarín Vásquez", ["Inter Milan"],
                                     "Fredy Guarín", text)


def test_a_page_that_is_not_about_a_footballer_fails():
    """A politician with the same name and a word about Milan is not our man."""
    text = "Fredy Guarín is a Colombian politician who studied in Milan."
    assert not looks_like_the_player("Fredy Alejandro Guarín Vásquez", ["Inter Milan"],
                                     "Fredy Guarín", text)


def test_someone_else_whose_page_mentions_football_later_fails():
    """A namesake who isn't a footballer, with football and the club further down."""
    text = ("James Wilson Smith (born 1940) is an English radio presenter. "
            + "He hosted a music show for many years. " * 15
            + "He was a lifelong supporter of Manchester United and loved football.")
    assert not looks_like_the_player("James Wilson", ["Manchester United"],
                                     "Jim Smith (presenter)", text)


def test_club_names_must_be_whole_words():
    """"inter" inside "international" is not Inter Milan."""
    text = "Fredy Guarín is a Colombian footballer and a former international."
    assert not looks_like_the_player("Fredy Alejandro Guarín Vásquez", ["Inter Milan"],
                                     "Fredy Guarín", text)


def test_a_shared_page_stays_with_the_player_it_names():
    """Seko Mohamed Fofana's page went to Mohamed Fofana too."""
    assert owners_to_drop(["Mohamed Fofana", "Seko Fofana"], "Seko Fofana") == ["Mohamed Fofana"]


def test_two_spellings_of_one_player_both_keep_the_page():
    """StatsBomb has "Yann Gérard M''Vila" and "Yann Gérard M'Vila"."""
    assert owners_to_drop(["Yann Gérard M''Vila", "Yann Gérard M'Vila"], "Yann M'Vila") == []


def test_a_player_is_found_after_skipping_a_namesake(monkeypatch):
    """The first hit is someone else, the second one is him."""
    pages = {
        "Fredy Guarín (politician)": "Fredy Guarín is a politician from Bogotá.",
        "Fredy Guarín": GUARIN,
    }
    wiki = Wikipedia()
    monkeypatch.setattr(wiki, "search", lambda query, limit=5: list(pages))
    monkeypatch.setattr(wiki, "page", lambda title: {
        "title": title, "page_id": 1, "url": "", "text": pages[title], "infobox": ""})
    page = wiki.find_player("Fredy Alejandro Guarín Vásquez", ["Inter Milan"])
    assert page["title"] == "Fredy Guarín"
    assert page["query"] == "Fredy Alejandro Guarín Vásquez"