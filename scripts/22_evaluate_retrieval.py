"""Compare the ways of searching the passages on 30 questions with known answers.

Five methods: by meaning, by keywords, both together, and the first and the
third with the question first rewritten in English by the LLM. Each one is
logged as a run in the MLflow experiment "rag-retrieval".

The rewritten questions are kept in evaluation/rewritten_questions.json, so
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

from football_ai.assistant import make_client, rewrite_question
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "football.duckdb"
QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "rag_questions.json"
REWRITES_PATH = PROJECT_ROOT / "evaluation" / "rewritten_questions.json"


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


def rewritten(questions: list[dict]) -> dict[str, str]:
    """Each question rewritten in English, from the file or from the LLM."""
    cache = json.loads(REWRITES_PATH.read_text(encoding="utf-8")) if REWRITES_PATH.exists() else {}
    todo = [q["question"] for q in questions if q["question"] not in cache]
    if todo:
        client, model = make_client()
        for question in todo:
            cache[question] = rewrite_question(client, model, question)
            print(f"  {question}\n    -> {cache[question]}")
            # The free plan allows 30 calls a minute
            time.sleep(2.5)
        REWRITES_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    return cache


def main() -> None:
    """Score every method on every question, print the table, log to MLflow."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        questions = known_pages(con, load_questions(QUESTIONS_PATH))
        rewrites = rewritten(questions)
        embedder = load_model()
        index = keyword_index(con)

        def methods(text: str, english: str) -> dict[str, list[int]]:
            meaning = dense_ranking(con, embed_query(embedder, text))
            meaning_en = dense_ranking(con, embed_query(embedder, english))
            return {
                "meaning": meaning,
                "keywords": index.ranking(text),
                "hybrid": fuse([meaning, index.ranking(text)]),
                "meaning, rewritten": meaning_en,
                "hybrid, rewritten": fuse([meaning_en, index.ranking(english)]),
            }

        rows, tops = [], {}
        for question in questions:
            rankings = methods(question["question"], rewrites[question["question"]])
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