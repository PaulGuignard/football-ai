"""Find the passages that answer a question.

Two ways of searching, and a mix of both.

- By meaning: passages and questions become vectors with
  multilingual-e5-small, small enough for a laptop without a graphics card
  and multilingual, so a question asked in French finds passages written in
  English. E5 models were trained with "query: " in front of questions and
  "passage: " in front of the texts they search, and work best when they
  get the same.
- By keywords: BM25, the classic ranking of search engines, which counts
  the question's words in each passage and gives rare words more weight.
  It catches exact words such as "penalties" or a nickname that the vectors
  can blur.
- Hybrid: both rankings merged by reciprocal rank fusion.
"""

import duckdb
import numpy as np
import pandas as pd

from football_ai.wiki import words

MODEL_NAME = "intfloat/multilingual-e5-small"
DIMENSIONS = 384
# How many candidates each search hands to the fusion
POOL = 50
# The usual constant of reciprocal rank fusion: it keeps the first place
# from counting much more than the next few
FUSION_K = 60


def load_model():
    """The embedding model, downloaded from Hugging Face the first time."""
    # Imported here so the rest of the project doesn't need it
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def passage_text(title: str, section: str, text: str) -> str:
    """What gets embedded for a passage.

    The page title goes first because passages often say "he" and never
    name the player.
    """
    return f"passage: {title}. {section}. {text}"


def embed_passages(model, passages: pd.DataFrame, batch_size: int = 32) -> np.ndarray:
    """One normalised vector per passage, as float32."""
    texts = [passage_text(t, s, x) for t, s, x in
             zip(passages["title"], passages["section"], passages["text"], strict=True)]
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        show_progress_bar=True).astype(np.float32)


def embed_query(model, question: str) -> np.ndarray:
    """The vector of a question."""
    return model.encode(f"query: {question}", normalize_embeddings=True).astype(np.float32)


def search(con: duckdb.DuckDBPyConnection, query: np.ndarray, k: int = 5) -> pd.DataFrame:
    """The k passages closest to a question vector, best first.

    With about 15,000 passages, comparing the question with all of them
    takes a fraction of a second, so there is no index to build or keep up
    to date.
    """
    return con.execute(f"""
        SELECT title, section, text, url,
               array_cosine_similarity(embedding, ?::FLOAT[{len(query)}]) AS score
        FROM player_chunks
        ORDER BY score DESC
        LIMIT ?
    """, [query.tolist(), k]).df()


def dense_ranking(con: duckdb.DuckDBPyConnection, query: np.ndarray, k: int = POOL) -> list[int]:
    """Ids of the k passages closest in meaning, best first."""
    return [row[0] for row in con.execute(f"""
        SELECT chunk_id FROM player_chunks
        ORDER BY array_cosine_similarity(embedding, ?::FLOAT[{len(query)}]) DESC
        LIMIT ?
    """, [query.tolist(), k]).fetchall()]


class KeywordIndex:
    """BM25 over the passages, kept in memory.

    Built in a few seconds from the table, so it is not stored anywhere.
    Words are lower case without accents, like the player matching.
    """

    def __init__(self, chunk_ids: list[int], texts: list[str]) -> None:
        # Imported here so the rest of the project doesn't need it
        from rank_bm25 import BM25Okapi

        self.chunk_ids = np.array(chunk_ids)
        self.bm25 = BM25Okapi([words(text) for text in texts])

    def ranking(self, query: str, k: int = POOL) -> list[int]:
        """Ids of the k passages that share the most telling words, best first."""
        scores = self.bm25.get_scores(words(query))
        best = np.argsort(-scores, kind="stable")[:k]
        return [int(self.chunk_ids[i]) for i in best if scores[i] > 0]


def keyword_index(con: duckdb.DuckDBPyConnection) -> KeywordIndex:
    """The BM25 index of every passage, with its page title and section."""
    rows = con.sql("SELECT chunk_id, title, section, text FROM player_chunks").fetchall()
    return KeywordIndex([r[0] for r in rows], [f"{r[1]} {r[2]} {r[3]}" for r in rows])


def fuse(rankings: list[list[int]], k: int = FUSION_K) -> list[int]:
    """Reciprocal rank fusion: each list gives 1 / (k + rank) to its passages.

    Only ranks are used, so the two searches don't need comparable scores. A
    passage near the top of both lists beats one at the top of a single one.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda chunk_id: -scores[chunk_id])


def passages_by_id(con: duckdb.DuckDBPyConnection, chunk_ids: list[int]) -> pd.DataFrame:
    """The passages with these ids, in the order given."""
    if not chunk_ids:
        return pd.DataFrame(columns=["chunk_id", "title", "section", "text", "url"])
    found = con.execute("""
        SELECT chunk_id, title, section, text, url FROM player_chunks
        WHERE list_contains(?, chunk_id)
    """, [chunk_ids]).df().set_index("chunk_id")
    return found.loc[chunk_ids].reset_index()


def hybrid_search(con: duckdb.DuckDBPyConnection, index: KeywordIndex, query: np.ndarray,
                  question: str, k: int = 5) -> pd.DataFrame:
    """The k passages ranked best by meaning and keywords together."""
    ids = fuse([dense_ranking(con, query), index.ranking(question)])[:k]
    return passages_by_id(con, ids)