"""Ask the scouting assistant a question from the command line.

Prints the answer, then the passages it was given, numbered like the
citations in the answer, with the link to each page. The question is
translated into English for the search, then searched by meaning and
keywords together, as chosen by the evaluation (script 22).

Usage:
    uv run python scripts/21_ask.py "Which wingers are known for their dribbling?"
Needs:
    GROQ_API_KEY in the .env file, and the player_chunks table from script 20
"""

import sys
from pathlib import Path

import duckdb

from football_ai.assistant import ask, make_client
from football_ai.retrieval import keyword_index, load_model
from football_ai.translation import player_names

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "football.duckdb"


def main() -> None:
    """Answer the question given on the command line."""
    if len(sys.argv) < 2:
        sys.exit('Usage: uv run python scripts/21_ask.py "your question"')
    question = " ".join(sys.argv[1:])

    client, model = make_client()
    embedder = load_model()
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        index = keyword_index(con)
        answer = ask(question, con, embedder, client, model, index=index,
                     names=player_names(con))

    if answer.searched != question:
        print(f"\nSearched for: {answer.searched}")
    print(f"\n{answer.text}\n\nSources ({model}):")
    for i, row in enumerate(answer.passages.itertuples(), start=1):
        print(f"  [{i}] {row.title} | {row.section}\n      {row.url}")


if __name__ == "__main__":
    main()