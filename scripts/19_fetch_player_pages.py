"""Download the English Wikipedia page of every player in the database.

The pages go into the player_pages table, with the search that found them.
Players with no page that passes the checks go into player_pages_missing, so
we can count them and look at why. Players already in either table are
skipped, so the script can be stopped and run again.

At the end, a page given to two players stays with the one whose name
matches its title best. The other one goes to player_pages_missing.

Try it on a few players first and check the matches by hand:
    uv run python scripts/19_fetch_player_pages.py --limit 20
Then everyone (about 2,200 players, roughly half an hour):
    uv run python scripts/19_fetch_player_pages.py
After a change to the checks, test the pages already saved again, without
downloading them, and try the players not found again:
    uv run python scripts/19_fetch_player_pages.py --recheck --retry-missing
Output:
    the player_pages and player_pages_missing tables in data/football.duckdb
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import requests

from football_ai.wiki import Wikipedia, looks_like_the_player, owners_to_drop

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "football.duckdb"

TABLES = """
CREATE TABLE IF NOT EXISTS player_pages (
    player     VARCHAR PRIMARY KEY,
    title      VARCHAR,
    page_id    BIGINT,
    url        VARCHAR,
    text       VARCHAR,
    query      VARCHAR,
    fetched_at TIMESTAMP
);
CREATE TABLE IF NOT EXISTS player_pages_missing (
    player     VARCHAR PRIMARY KEY,
    teams      VARCHAR,
    tried_at   TIMESTAMP
);
"""

# Every club a player turned out for, the one he played most for first
PLAYER_TEAMS = """
WITH played AS (
    SELECT player, team, COUNT(DISTINCT match_id) AS matches
    FROM events
    WHERE player IS NOT NULL
    GROUP BY player, team
)
SELECT player, LIST(team ORDER BY matches DESC) AS teams, SUM(matches) AS matches
FROM played
GROUP BY player
"""

# Hashing the names gives a fixed order that isn't alphabetical, so a test on
# 20 players mixes leagues and clubs
PLAYERS_TO_FETCH = f"""
SELECT * FROM ({PLAYER_TEAMS})
WHERE player NOT IN (SELECT player FROM player_pages)
  AND player NOT IN (SELECT player FROM player_pages_missing)
ORDER BY hash(player)
"""


def mark_missing(con: duckdb.DuckDBPyConnection, player: str, teams: list[str]) -> None:
    """Move a player from the pages to the missing list."""
    con.execute("DELETE FROM player_pages WHERE player = ?", [player])
    con.execute("INSERT OR REPLACE INTO player_pages_missing VALUES (?, ?, ?)",
                [player, ", ".join(teams), datetime.now(timezone.utc)])


def recheck(con: duckdb.DuckDBPyConnection, teams_of: dict[str, list[str]]) -> None:
    """Run the current checks again on the pages already saved.

    The club check is left out: it often needs the infobox, which isn't
    saved, and it was already passed when the page was downloaded.
    """
    pages = con.sql("SELECT player, title, text FROM player_pages ORDER BY player").fetchall()
    dropped = [(player, title) for player, title, text in pages
               if not looks_like_the_player(player, teams_of[player], title, text,
                                            check_club=False)]
    for player, title in dropped:
        mark_missing(con, player, teams_of[player])
        print(f"  dropped  {player} -> {title}")
    print(f"Rechecked {len(pages)} pages, {len(dropped)} no longer pass")


def settle_shared_pages(con: duckdb.DuckDBPyConnection, teams_of: dict[str, list[str]]) -> None:
    """When two players got the same page, keep it for the one it names."""
    shared = con.sql("""
        SELECT title, LIST(player ORDER BY player) AS players
        FROM player_pages
        GROUP BY title
        HAVING COUNT(*) > 1
    """).fetchall()
    for title, players in shared:
        for player in owners_to_drop(players, title):
            mark_missing(con, player, teams_of[player])
            print(f"  shared   {player} loses {title}")


def main() -> None:
    """Fetch the pages of the players not tried yet."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="only this many players, for a test")
    parser.add_argument("--recheck", action="store_true",
                        help="test the saved pages again with the current checks")
    parser.add_argument("--retry-missing", action="store_true",
                        help="look again for the players not found last time")
    args = parser.parse_args()

    wiki = Wikipedia()
    with duckdb.connect(str(DB_PATH)) as con:
        con.execute(TABLES)
        teams_of = {player: teams for player, teams, _ in con.sql(PLAYER_TEAMS).fetchall()}
        if args.recheck:
            recheck(con, teams_of)
        if args.retry_missing:
            con.execute("DELETE FROM player_pages_missing")

        todo = con.sql(PLAYERS_TO_FETCH).fetchall()
        if args.limit:
            todo = todo[: args.limit]
        print(f"{len(todo)} players to look up")

        found = 0
        for i, (player, teams, matches) in enumerate(todo, start=1):
            try:
                page = wiki.find_player(player, teams)
            except requests.RequestException as error:
                # Not marked as missing, so the next run tries him again
                print(f"{i:>5}  {player} -> skipped, Wikipedia kept failing ({error})")
                continue
            if page:
                found += 1
                con.execute("INSERT INTO player_pages VALUES (?, ?, ?, ?, ?, ?, ?)",
                            [player, page["title"], page["page_id"], page["url"],
                             page["text"], page["query"], datetime.now(timezone.utc)])
                result = f"-> {page['title']}  ({len(page['text'].split()):,} words)"
            else:
                mark_missing(con, player, teams)
                result = "-> not found"
            print(f"{i:>5}  {player} ({teams[0]}, {matches} matches) {result}")
        print(f"\nFound {found} of {len(todo)} players")

        settle_shared_pages(con, teams_of)
        totals = con.sql("""
            SELECT (SELECT COUNT(*) FROM player_pages) AS pages,
                   (SELECT COUNT(*) FROM player_pages_missing) AS missing,
                   (SELECT SUM(LENGTH(text) - LENGTH(REPLACE(text, ' ', '')) + 1)
                    FROM player_pages) AS words
        """).fetchone()
        print(f"In the database: {totals[0]} pages, {totals[1]} players without one, "
              f"about {totals[2] or 0:,} words")


if __name__ == "__main__":
    main()