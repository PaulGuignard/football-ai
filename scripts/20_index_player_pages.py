"""Cut the players' Wikipedia pages into passages and embed them.

Each page is cut once, even when StatsBomb spells one player two ways and
both spellings point to it. The passages and their vectors go into the
player_chunks table, which player_pages links back to the players through
the page title. Three questions at the end show what the search finds.

Usage:
    uv run python scripts/20_index_player_pages.py
Output:
    the player_chunks table in data/football.duckdb
"""

import time
from pathlib import Path

import duckdb
import pandas as pd

from football_ai.chunks import chunk_page, count_words
from football_ai.retrieval import (
    DIMENSIONS,
    embed_passages,
    embed_query,
    load_model,
    search,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "football.duckdb"

QUESTIONS = [
    "fast winger who dribbles past defenders",
    "un milieu créatif qui fait de bonnes passes",
    "goalkeeper known for saving penalties",
]


def main() -> None:
    """Cut, embed, store, then try a few questions."""
    with duckdb.connect(str(DB_PATH)) as con:
        pages = con.sql("""
            SELECT DISTINCT title, url, text FROM player_pages ORDER BY title
        """).fetchall()
        rows = []
        for title, url, text in pages:
            rows += [chunk | {"url": url} for chunk in chunk_page(title, text)]
        chunks = pd.DataFrame(rows)
        sizes = chunks["text"].map(count_words)
        print(f"{len(pages):,} pages cut into {len(chunks):,} passages, "
              f"{sizes.median():.0f} words in the middle one, {sizes.max()} at most")

        model = load_model()
        start = time.perf_counter()
        vectors = embed_passages(model, chunks)
        print(f"Embedded in {time.perf_counter() - start:.0f} s")

        chunks["embedding"] = list(vectors)
        chunks.insert(0, "chunk_id", range(len(chunks)))
        con.register("new_chunks", chunks)
        con.execute(f"""
            CREATE OR REPLACE TABLE player_chunks AS
            SELECT chunk_id, title, url, section, position, text,
                   embedding::FLOAT[{DIMENSIONS}] AS embedding
            FROM new_chunks
        """)
        con.unregister("new_chunks")

        for question in QUESTIONS:
            print(f"\n{question}")
            found = search(con, embed_query(model, question), k=3)
            for row in found.itertuples():
                snippet = row.text[:140].replace("\n", " ")
                print(f"  {row.score:.3f}  {row.title} | {row.section}\n         {snippet}...")


if __name__ == "__main__":
    main()