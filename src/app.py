import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.model_config import API_KEY_ENV_VAR, MODEL_PROVIDER

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Music Recommender",
    layout="wide",
)

# ── Constants ─────────────────────────────────────────────────────────────────

_CSV_PATH = Path(__file__).parent.parent / "data" / "songs.csv"

_EXAMPLE_QUERIES = [
    "Chill acoustic vibes",
    "High energy workout",
    "Nostalgic happy tunes",
]

# ── Cached resources ──────────────────────────────────────────────────────────

@st.cache_data
def load_catalog() -> pd.DataFrame:
    return pd.read_csv(_CSV_PATH)


@st.cache_resource
def load_pipeline():
    """Load the RAG pipeline once and reuse across reruns."""
    from src.rag_pipeline import MusicRAGPipeline
    return MusicRAGPipeline()


# ── API key check ─────────────────────────────────────────────────────────────

def api_key_missing() -> bool:
    return not os.getenv(API_KEY_ENV_VAR)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Song Catalog")
    st.caption(
        "This system uses RAG — it retrieves relevant songs from the catalog, "
        "then uses AI to generate personalized recommendations."
    )
    st.dataframe(load_catalog(), width="stretch", hide_index=True)

# ── Main area ─────────────────────────────────────────────────────────────────

st.title("AI Music Recommender")
st.write(
    "Describe your mood, energy level, or what you're doing — "
    f"the system retrieves matching songs and asks {MODEL_PROVIDER} to explain why they fit."
)

# API key warning (non-crashing)
if api_key_missing():
    st.warning(
        f"**{API_KEY_ENV_VAR} is not set.**\n\n"
        "To use this app:\n"
        "1. Copy `.env.example` to `.env`\n"
        f"2. Add your API key: `{API_KEY_ENV_VAR}=...`\n"
        "3. Restart the app with `streamlit run src/app.py`",
        icon="⚠️",
    )
    st.stop()

# Query input
query = st.text_input(
    "What are you looking for?",
    placeholder='e.g. "something moody and slow for a rainy afternoon"',
)

# Example query buttons
st.caption("Or try an example:")
cols = st.columns(len(_EXAMPLE_QUERIES))
for col, example in zip(cols, _EXAMPLE_QUERIES):
    if col.button(example, width="stretch"):
        query = example

# Run pipeline when there is a query
if query:
    with st.spinner("Retrieving songs and generating recommendation..."):
        pipeline = load_pipeline()
        result = pipeline.recommend(query)

    meta = result["metadata"]

    # AI recommendation
    st.subheader("Recommendation")
    st.markdown(result["ai_recommendation"])

    # "How this works" expander
    with st.expander("How this works", expanded=False):
        st.caption(
            f"Retrieval: **{meta['retrieval_time_ms']:.0f} ms** — "
            f"Generation: **{meta['generation_time_ms']:.0f} ms** — "
            f"Model: `{meta['model_used']}`"
        )

        st.markdown("**Songs retrieved from catalog:**")
        rows = [
            {
                "Title":       s["title"],
                "Artist":      s["artist"],
                "Genre":       s["genre"],
                "Mood":        s["mood"],
                "Energy":      round(s["energy"], 2),
                "Tags":        s.get("mood_tags", ""),
            }
            for s in result["retrieved_songs"]
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
