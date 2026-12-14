"""Answer a scouting question from the players' Wikipedia passages.

This is the generation half of the RAG: the search finds the passages
closest to the question, and an LLM writes the answer from them alone,
citing each passage it uses as [1], [2]... so every claim can be checked
against its page.

The LLM is reached through the OpenAI client, which many providers accept.
Groq is the default because its free plan needs no card. Another provider,
or a model running locally with Ollama, only needs LLM_BASE_URL, LLM_MODEL
and LLM_API_KEY in the .env file.
"""

import os
import re
from dataclasses import dataclass

import duckdb
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from football_ai.retrieval import KeywordIndex, embed_query, hybrid_search, search

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
# Groq retired its Llama models in August 2026 and points to this one instead
DEFAULT_MODEL = "openai/gpt-oss-120b"
PASSAGES = 6

INSTRUCTIONS = """You help football scouts. You answer questions about players \
using only the numbered passages from Wikipedia given with the question.

Rules:
- Use only what the passages say. Do not add facts from your own memory.
- After each claim, cite the passages it comes from, like [1] or [2][4].
- If the passages do not answer the question, say so plainly instead of guessing.
- These pages describe players around the 2015/16 season and their careers \
since. Do not present anything as today's situation.
- Answer in the language of the question, in a few short sentences or a short list."""


REWRITE_INSTRUCTIONS = """Rewrite the user's question as a short English search \
query for English Wikipedia pages about footballers. Keep every name, club, \
nickname, number and season that the question gives. Use the words a \
Wikipedia article would use.

Never add a player's name that is not in the question, even if you think you \
know the answer: the search has to find it. Do not add words such as \
"Wikipedia", "article" or "query". Answer with the query only."""


@dataclass
class Answer:
    """What the assistant says, and the passages it was given."""

    text: str
    passages: pd.DataFrame


def make_client() -> tuple[OpenAI, str]:
    """A client for the LLM and the name of the model, read from the .env file."""
    load_dotenv()
    api_key = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("No API key: put GROQ_API_KEY=... in the .env file "
                           "at the root of the project")
    client = OpenAI(base_url=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL), api_key=api_key)
    return client, os.getenv("LLM_MODEL", DEFAULT_MODEL)


def format_passages(passages: pd.DataFrame) -> str:
    """The passages as the LLM reads them, numbered from 1."""
    blocks = [f"[{i}] {row.title} | {row.section}\n{row.text}"
              for i, row in enumerate(passages.itertuples(), start=1)]
    return "\n\n".join(blocks)


def build_messages(question: str, passages: pd.DataFrame) -> list[dict]:
    """The conversation sent to the LLM: the rules, then the passages and the question."""
    return [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": f"Passages:\n\n{format_passages(passages)}\n\n"
                                    f"Question: {question}"},
    ]


def rewrite_question(client: OpenAI, model: str, question: str) -> str:
    """The question as an English search query, in the words of the pages.

    The passages are in English, and a short question in French finds them
    less well than the same idea written the way Wikipedia writes it.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": REWRITE_INSTRUCTIONS},
                  {"role": "user", "content": question}],
        temperature=0,
        reasoning_effort="low",
    )
    return tidy(response.choices[0].message.content).strip('"')


def tidy(text: str) -> str:
    """The answer with plain [1] citations.

    gpt-oss was trained to cite web pages its own way, with wide brackets
    and line numbers: 【1】 or [1†L1-L4]. Both become [1], like the list of
    sources printed under the answer.
    """
    text = text.strip().replace("【", "[").replace("】", "]")
    return re.sub(r"\[(\d+)†[^\]]*\]", r"[\1]", text)


def ask(question: str, con: duckdb.DuckDBPyConnection, embedder, client: OpenAI,
        model: str, index: KeywordIndex | None = None, k: int = PASSAGES) -> Answer:
    """Find the passages for a question and have the LLM answer from them.

    With a keyword index the search is hybrid, the method that found the
    right player most often in the evaluation (80% of questions against 73%
    for meaning alone). Without one it searches by meaning only.
    """
    vector = embed_query(embedder, question)
    if index is None:
        passages = search(con, vector, k=k)
    else:
        passages = hybrid_search(con, index, vector, question, k=k)
    response = client.chat.completions.create(
        model=model,
        messages=build_messages(question, passages),
        temperature=0,
        # The free plan counts tokens: little thinking is needed to read six passages
        reasoning_effort="low",
    )
    return Answer(text=tidy(response.choices[0].message.content), passages=passages)