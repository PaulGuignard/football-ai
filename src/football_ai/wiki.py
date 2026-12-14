"""Find each player's English Wikipedia page and keep its text.

These pages are the texts the scouting assistant will search. StatsBomb
gives full legal names ("Fredy Alejandro Guarín Vásquez") while Wikipedia
titles use the name people know ("Fredy Guarín"), and many players share a
name. So a page is only kept when it reads like the right person: a
footballer, named in the title or at the very start of the page, who played
for the club he played for in our data.
"""

import re
import time
import unicodedata

import requests

API_URL = "https://en.wikipedia.org/w/api.php"
# Wikimedia asks every script to say who it is
USER_AGENT = "football-ai/0.1 (https://github.com/PaulGuignard/football-ai)"
PAUSE_SECONDS = 0.3
RETRIES = 5

# A retired player's page may only say "former goalkeeper" or "football coach",
# and an American one says "soccer player"
FOOTBALL_WORDS = {
    "footballer", "football", "soccer", "goalkeeper", "defender", "midfielder",
    "forward", "striker", "winger",
}

# Words found in many club names, useless to tell clubs apart
GENERIC_CLUB_WORDS = {
    "ac", "afc", "as", "rc", "ogc", "ud", "fc", "cf", "real", "city", "united",
    "club", "de", "la", "stade", "olympique", "sporting", "saint", "west",
}


def clean_name(player: str) -> str:
    """StatsBomb sometimes doubles apostrophes ("N''Golo") or uses a quote mark."""
    name = player.replace("''", "'").replace('"', "'")
    return " ".join(name.split())


def normalize(text: str) -> str:
    """Lower case without accents, so "Guarín" and "Guarin" compare equal."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


def words(text: str) -> list[str]:
    """Whole words only, so "inter" doesn't match "international"."""
    return re.findall(r"[a-z0-9]+", normalize(text))


def name_tokens(player: str) -> list[str]:
    """The parts of a name worth looking for, "da" and "de" left out."""
    return [t for t in words(clean_name(player)) if len(t) >= 3]


def club_keywords(team: str) -> list[str]:
    """The words of a club name that point to that club: "deportivo" and "coruna"."""
    return [w for w in words(team) if w not in GENERIC_CLUB_WORDS and len(w) >= 3]


def bare_title(title: str) -> str:
    """"Pedro (footballer, born 1987)" -> "Pedro"."""
    return title.split(" (")[0]


def subject(text: str) -> str:
    """Who the page is about: the first sentence up to "is a" or "was a".

    That part holds every name of the player, "Tyias Charles Browning (born
    1994), also known as Jiang Guangtai, is..." or "Mikel John Obi (born John
    Michael Nchekwube Obinna; 1987) is...". Teammates only come later, so a
    short page that names one in its second sentence doesn't pass for him.
    """
    start = text[:400]
    cuts = [i for i in (start.find(" is "), start.find(" was ")) if i > 0]
    return start[: min(cuts)] if cuts else start[:150]


def search_queries(player: str, team: str) -> list[str]:
    """Searches to try in order, from the full name to the short ones.

    Spanish and Portuguese names often put the father's surname second to
    last, so "Fredy Alejandro Guarín Vásquez" is known as "Fredy Guarín".
    """
    name = clean_name(player)
    parts = name.split()
    club = " ".join(club_keywords(team)[:1])
    queries = [name]
    if len(parts) >= 3:
        queries += [f"{parts[0]} {parts[-1]} {club}", f"{parts[0]} {parts[-2]} {club}"]
    elif len(parts) == 2:
        queries.append(f"{name} {club}")
    # Same search twice is a wasted call
    return list(dict.fromkeys(q.strip() for q in queries))


def looks_like_the_player(player: str, teams: list[str], title: str, text: str,
                          infobox: str = "", check_club: bool = True) -> bool:
    """Whether a page is about this footballer and not a namesake or a teammate.

    Three checks: the opening says he is a footballer, two parts of his name
    (or the only one) are in the title or the subject of the first sentence,
    and one of his clubs from our data is named in the page or in its
    infobox. Short pages often list the clubs in the infobox only.

    The football word has to be in the opening: a TV presenter whose page
    mentions football and Manchester further down is not a footballer.
    check_club=False is for pages saved without their infobox.
    """
    if not set(words(text[:400])) & FOOTBALL_WORDS:
        return False
    body = set(words(text))
    named = set(words(bare_title(title))) | set(words(subject(text)))
    tokens = name_tokens(player)
    if sum(t in named for t in tokens) < min(2, len(tokens)):
        return False
    if not check_club:
        return True
    clubs = body | set(words(infobox))
    return any(k in clubs for team in teams for k in club_keywords(team))


def title_match(player: str, title: str) -> int:
    """How many words of the page title are in the player's name.

    Used when two players got the same page: "Seko Fofana" shares two words
    with the page "Seko Fofana", "Mohamed Fofana" only one.
    """
    tokens = set(name_tokens(player))
    return sum(w in tokens for w in words(bare_title(title)))


def owners_to_drop(players: list[str], title: str) -> list[str]:
    """The players who should lose a page that several of them were given.

    The best match keeps it. Ties all keep it, since StatsBomb sometimes
    spells one player two ways ("Yann Gérard M''Vila" and "M'Vila").
    """
    scores = {p: title_match(p, title) for p in players}
    best = max(scores.values())
    return [p for p, score in scores.items() if score < best]


class Wikipedia:
    """A small client for the two calls we need: search, then read a page."""

    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT

    def _get(self, **params) -> dict:
        """One API call, with a short pause so we stay polite.

        A timeout, a busy server or an error from the API (often "too many
        requests") is tried again after a longer and longer wait, so one bad
        answer doesn't stop a run of two thousand players.
        """
        params |= {"format": "json", "formatversion": 2}
        for attempt in range(RETRIES):
            try:
                response = self.session.get(API_URL, params=params, timeout=30)
                if response.status_code == 429 or response.status_code >= 500:
                    raise requests.HTTPError(f"status {response.status_code}")
                response.raise_for_status()
                data = response.json()
                # The API can answer 200 with an error inside instead of results
                if "error" in data:
                    error = data["error"]
                    raise requests.HTTPError(f"{error.get('code')}: {error.get('info')}")
                time.sleep(PAUSE_SECONDS)
                return data
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as error:
                if attempt == RETRIES - 1:
                    raise
                wait = 10 * 2**attempt
                print(f"        Wikipedia: {error}, trying again in {wait}s")
                time.sleep(wait)
        raise RuntimeError("unreachable")

    def search(self, query: str, limit: int = 5) -> list[str]:
        """Titles of the articles that best match a query."""
        data = self._get(action="query", list="search", srsearch=query,
                         srlimit=limit, srnamespace=0)
        return [hit["title"] for hit in data["query"]["search"]]

    def page(self, title: str) -> dict | None:
        """Plain text, infobox, id and address of an article.

        The plain text leaves the infobox out, so the top of the page is
        asked for as wikitext in the same call. None for disambiguation pages.
        """
        data = self._get(action="query", prop="extracts|pageprops|info|revisions",
                         inprop="url", explaintext=1, redirects=1, titles=title,
                         rvprop="content", rvslots="main", rvsection=0)
        page = data["query"]["pages"][0]
        if page.get("missing") or "disambiguation" in page.get("pageprops", {}):
            return None
        revisions = page.get("revisions") or [{}]
        infobox = revisions[0].get("slots", {}).get("main", {}).get("content", "")
        return {"title": page["title"], "page_id": page["pageid"], "url": page["fullurl"],
                "text": page.get("extract", ""), "infobox": infobox}

    def find_player(self, player: str, teams: list[str]) -> dict | None:
        """The page of a player, or None when no candidate passes the checks."""
        seen = set()
        for query in search_queries(player, teams[0]):
            for title in self.search(query):
                if title in seen:
                    continue
                seen.add(title)
                page = self.page(title)
                if page and looks_like_the_player(player, teams, page["title"],
                                                  page["text"], page["infobox"]):
                    return page | {"query": query}
        return None