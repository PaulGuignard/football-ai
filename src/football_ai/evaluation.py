"""Score the passage search on questions whose answers we know.

Each question comes with the players whose page should come up. The search
only finds passages, so a question counts as answered when a passage from
one of those pages is among the first few. Only the search is scored here,
not the LLM: if the right passage never reaches it, no answer can be right.

Two numbers per search method:
- hit rate at 5: the share of questions with a good page in the first 5
  passages, the ones the LLM mostly relies on;
- mean reciprocal rank: 1 when a good page comes first, 1/2 when it comes
  second, and so on down to 0 when none of the first 10 is good. It
  rewards putting the answer at the top, not just somewhere in the list.
"""

import json
from pathlib import Path

import pandas as pd

DEPTH = 10


def load_questions(path: Path) -> list[dict]:
    """The questions with their language, kind and expected pages."""
    return json.loads(path.read_text(encoding="utf-8"))


def first_hit(titles: list[str], expected: list[str]) -> int | None:
    """The rank, from 1, of the first passage from an expected page."""
    wanted = set(expected)
    return next((rank for rank, title in enumerate(titles, start=1) if title in wanted), None)


def summarize(results: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Hit rate at k and mean reciprocal rank per method, overall and by group.

    results has one row per method and question, with the rank of the
    first good passage (missing when none came up).
    """
    rank = pd.to_numeric(results["rank"], errors="coerce")
    scored = results.assign(hit=rank.le(k), reciprocal=(1 / rank).fillna(0.0))
    columns = {"all": scored}
    for name, part in scored.groupby("kind"):
        columns[name] = part
    for name, part in scored.groupby("language"):
        columns[name] = part
    table = pd.DataFrame({
        f"hit@{k} {name}": part.groupby("method", sort=False)["hit"].mean()
        for name, part in columns.items()
    })
    table["MRR all"] = scored.groupby("method", sort=False)["reciprocal"].mean()
    return table