"""Compare the ways of searching the passages on 30 questions with known answers.

Five methods: by meaning, by keywords, both together, and the first and the
third with the question first translated into English by the LLM. A
translation that adds a player's name the question didn't give is thrown
away and the question is searched as asked (see translation.py). Each method
is logged as a run in the MLflow experiment "rag-retrieval".

The LLM's translations are kept in evaluation/translated_questions.json, so
running the script again costs no LLM call and gives the same numbers.

Usage:
    uv run python scripts/22_evaluate_retrieval.py
Needs:
    the player_chunks table from script 20, GROQ_API_KEY in .env the first time
"""

import json
import time
from pathlib import Path

import duckdb
import mlflow
import pandas as pd

from football_ai.assistant import make_client
from football_ai.evaluation import DEPTH, first_hit, load_questions, summarize
from football_ai.retrieval import (
    dense_ranking,
    embed_query,
    fuse,
    keyword_index,
    load_model,
    passages_by_id,
)
from football_ai.tracking import use_experiment
from football_ai.translation import leaked_names, player_names, raw_translation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "football.duckdb"
QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "rag_questions.json"
TRANSLATIONS_PATH = PROJECT_ROOT / "evaluation" / "translated_questions.json"


def known_pages(con: duckdb.DuckDBPyConnection, questions: list[dict]) -> list[dict]:
    """The questions with only the expected pages that exist in the database.

    A typo in a title would quietly count as a miss, so each one left out
    is printed.
    """
    titles = {row[0] for row in con.sql("SELECT DISTINCT title FROM player_pages").fetchall()}
    kept = []
    for question in questions:
        missing = [t for t in question["expected"] if t not in titles]
        for title in missing:
            print(f"  question {question['id']}: no page called {title!r}, left out")
        expected = [t for t in question["expected"] if t in titles]
        if expected:
            kept.append(question | {"expected": expected})
    return kept


def translations(questions: list[dict]) -> dict[str, str]:
    """The LLM's translation of each question, from the file or from the LLM."""
    path = TRANSLATIONS_PATH
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [q["question"] for q in questions if q["question"] not in cache]
    if todo:
        client, model = make_client()
        for question in todo:
            cache[question] = raw_translation(client, model, question)
            print(f"  {question}\n    -> {cache[question]}")
            # The free plan allows 30 calls a minute
            time.sleep(2.5)
        path.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cache


def main() -> None:
    """Score every method on every question, print the table, log to MLflow."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        questions = known_pages(con, load_questions(QUESTIONS_PATH))
        raw = translations(questions)
        names = player_names(con)
        english = {}
        for question in (q["question"] for q in questions):
            leaks = leaked_names(question, raw[question], names)
            english[question] = question if leaks else raw[question]
            if leaks:
                print(f"  translation dropped, it adds {leaks}: {question}")
        embedder = load_model()
        index = keyword_index(con)

        def methods(text: str, translated: str) -> dict[str, list[int]]:
            meaning = dense_ranking(con, embed_query(embedder, text))
            meaning_en = dense_ranking(con, embed_query(embedder, translated))
            return {
                "meaning": meaning,
                "keywords": index.ranking(text),
                "hybrid": fuse([meaning, index.ranking(text)]),
                "meaning, translated": meaning_en,
                "hybrid, translated": fuse([meaning_en, index.ranking(translated)]),
            }

        rows, tops = [], {}
        for question in questions:
            rankings = methods(question["question"], english[question["question"]])
            for method, ids in rankings.items():
                titles = list(passages_by_id(con, ids[:DEPTH])["title"])
                rows.append({"method": method, "id": question["id"],
                             "kind": question["kind"], "language": question["language"],
                             "rank": first_hit(titles, question["expected"])})
                tops[method, question["id"]] = titles[:5]

    results = pd.DataFrame(rows)
    table = summarize(results)
    print(f"\n{len(questions)} questions\n")
    print(table.round(2).to_string())

    use_experiment("rag-retrieval")
    for method, scores in table.iterrows():
        with mlflow.start_run(run_name=method):
            mlflow.log_params({"method": method, "questions": len(questions),
                               "embedding_model": "multilingual-e5-small"})
            mlflow.log_metrics({name.replace("@", "_at_").replace(" ", "_"): value
                                for name, value in scores.items()})

    best = table["hit@5 all"].idxmax()
    print(f"\nMissed by the best method ({best}), with its first 5 pages:")
    for question in questions:
        mine = results["method"].eq(best) & results["id"].eq(question["id"])
        rank = results.loc[mine, "rank"].iloc[0]
        if pd.isna(rank) or rank > 5:
            print(f"  {question['id']}. {question['question']}\n"
                  f"     expected {question['expected'][:3]}...\n"
                  f"     got {tops[best, question['id']]}")


if __name__ == "__main__":
    main()