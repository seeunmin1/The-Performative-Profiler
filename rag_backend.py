# src/rag_backend.py

############################################
# RAG BACKEND
############################################
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from functools import lru_cache


DATA_PATH = "data/ca_cafes_rag_docs.parquet"
INDEX_PATH = "data/ca_cafe_index.faiss"
MODEL_NAME = "all-MiniLM-L6-v2"

##########################################
# Importing RAG documentation
##########################################
@lru_cache()
def load_rag_df() -> pd.DataFrame:
    """Load the RAG cafe docs."""
    df = pd.read_parquet(DATA_PATH)
    # Ensure expected columns exist
    assert "doc_text" in df.columns
    assert "name" in df.columns
    assert "city" in df.columns
    return df

# loading data sources and modeling from Colab 
@lru_cache()
def load_index():
    """Load FAISS index from disk."""
    index = faiss.read_index(INDEX_PATH)
    return index


@lru_cache()
def load_model():
    """Load the sentence transformer model (same as Colab)."""
    return SentenceTransformer(MODEL_NAME)


def get_cities():
    """Return sorted list of unique cities in the dataset."""
    df = load_rag_df()
    cities = sorted(df["city"].dropna().unique().tolist())
    return cities


def build_query(drink: str, sweetness: int, noise: int, vibe_text: str, city: str) -> str:
    """Convert UI selections -> text query for embeddings."""
    base = (
        f"User wants a {drink} place in {city}, "
        f"sweetness level {sweetness} (1=less sweet, 5=very sweet), "
        f"noise level {noise} (1=very quiet, 5=very loud). "
        f"Desired vibe: {vibe_text}. "
        "Find cafes that match ambience, drink style, and vibe."
    )
    return base


def retrieve_cafes(query_text: str, k: int = 5) -> pd.DataFrame:
    """RAG retrieval: embed query, search FAISS, return top-k cafes."""
    df = load_rag_df()
    index = load_index()
    model = load_model()

    q_emb = model.encode([query_text]).astype("float32")
    D, I = index.search(q_emb, k)

    # I is shape (1, k)
    result = df.iloc[I[0]].copy()
    result["score"] = D[0]
    return result


def recommend_cafes(
    drink: str,
    sweetness: int,
    noise: int,
    vibe_text: str,
    city: str,
    k: int = 5,
) -> pd.DataFrame:
    """High-level function for the app: from UI inputs -> recommended cafes."""
    query = build_query(drink, sweetness, noise, vibe_text, city)
    candidates = retrieve_cafes(query, k=k)

    # Filter to exact city if requested
    if city:
        filtered = candidates[candidates["city"] == city]
        if not filtered.empty:
            candidates = filtered

    # Sort by distance (lower score = better match)
    candidates = candidates.sort_values("score", ascending=True)

    return candidates
