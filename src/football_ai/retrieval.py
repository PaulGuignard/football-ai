"""Turn passages and questions into vectors, and find the closest passages.

The model is multilingual-e5-small: small enough for a laptop without a
graphics card, and multilingual, so a question asked in French finds
passages written in English. E5 models were trained with "query: " in front
of questions and "passage: " in front of the texts they search, and work
best when they get the same.
"""

import duckdb
import numpy as np
import pandas as pd

MODEL_NAME = "intfloat/multilingual-e5-small"
DIMENSIONS = 384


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