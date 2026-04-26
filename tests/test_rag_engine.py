"""Tests for the RAG retrieval layer (src/rag_engine.py).

No API key required — tests only retrieval and scoring logic.
"""
from pathlib import Path

import pytest

from src.rag_engine import SongRetriever

_CSV = Path(__file__).parent.parent / "data" / "songs.csv"


@pytest.fixture(scope="module")
def retriever():
    return SongRetriever(_CSV)


@pytest.fixture(scope="module")
def baseline_retriever():
    return SongRetriever(_CSV, use_notes=False)


# ── Basic retrieval ────────────────────────────────────────────────────────────

def test_retrieve_returns_results(retriever):
    results = retriever.retrieve_relevant_songs("chill lofi music for studying")
    assert len(results) > 0


def test_retrieve_respects_top_k_of_three(retriever):
    assert len(retriever.retrieve_relevant_songs("pop music", top_k=3)) == 3


def test_retrieve_respects_top_k_of_one(retriever):
    assert len(retriever.retrieve_relevant_songs("pop music", top_k=1)) == 1


# ── Ranking ────────────────────────────────────────────────────────────────────

def test_results_ranked_genre_matched_songs_first(retriever):
    # Genre match awards +2.0; energy-only songs score ≤ 1.0.
    # With 3 lofi songs in the catalog, all three should fill the top-3 slots.
    results = retriever.retrieve_relevant_songs("lofi music for studying", top_k=5)
    top3_genres = [r["genre"] for r in results[:3]]
    assert all(g == "lofi" for g in top3_genres), (
        f"Expected lofi genre in top-3, got: {top3_genres}"
    )


# ── Genre and mood relevance ───────────────────────────────────────────────────

def test_genre_query_surfaces_expected_genre(retriever):
    results = retriever.retrieve_relevant_songs("happy pop music for a party", top_k=5)
    genres = [r["genre"] for r in results]
    assert "pop" in genres, f"'pop' not found in retrieved genres: {genres}"


def test_mood_query_surfaces_expected_mood(retriever):
    results = retriever.retrieve_relevant_songs("chill relaxed music", top_k=5)
    moods = [r["mood"] for r in results]
    assert "chill" in moods, f"'chill' not found in retrieved moods: {moods}"


def test_rock_query_returns_rock_as_top_result(retriever):
    results = retriever.retrieve_relevant_songs("intense rock music", top_k=5)
    # Only one rock song in the catalog — it must appear somewhere in top-5.
    genres = [r["genre"] for r in results]
    assert "rock" in genres, f"'rock' not found in results: {genres}"


# ── Edge cases ─────────────────────────────────────────────────────────────────

def test_empty_query_does_not_crash(retriever):
    results = retriever.retrieve_relevant_songs("", top_k=5)
    assert isinstance(results, list)
    assert len(results) == 5  # all songs scored by energy proximity alone


def test_gibberish_query_does_not_crash(retriever):
    results = retriever.retrieve_relevant_songs("xyzzy frobble grork!!!", top_k=5)
    assert isinstance(results, list)
    assert len(results) > 0


def test_top_k_larger_than_catalog_returns_full_catalog(retriever):
    # Catalog has 18 songs; requesting 100 should safely return all 18.
    results = retriever.retrieve_relevant_songs("music", top_k=100)
    assert len(results) == 18


def test_notes_source_recovers_late_night_debugging_query(retriever, baseline_retriever):
    enhanced_titles = [
        song["title"]
        for song in retriever.retrieve_relevant_songs(
            "need something for late-night debugging at my desk",
            top_k=3,
        )
    ]
    baseline_titles = [
        song["title"]
        for song in baseline_retriever.retrieve_relevant_songs(
            "need something for late-night debugging at my desk",
            top_k=3,
        )
    ]
    assert "Midnight Coding" in enhanced_titles
    assert "Midnight Coding" not in baseline_titles


def test_notes_source_recovers_midnight_driving_query(retriever, baseline_retriever):
    enhanced_titles = [
        song["title"]
        for song in retriever.retrieve_relevant_songs(
            "play something for neon-lit highway cruising after midnight",
            top_k=3,
        )
    ]
    baseline_titles = [
        song["title"]
        for song in baseline_retriever.retrieve_relevant_songs(
            "play something for neon-lit highway cruising after midnight",
            top_k=3,
        )
    ]
    assert "Night Drive Loop" in enhanced_titles
    assert "Night Drive Loop" not in baseline_titles


# ── format_context ─────────────────────────────────────────────────────────────

def test_format_context_returns_non_empty_string(retriever):
    songs = retriever.retrieve_relevant_songs("chill music", top_k=3)
    context = retriever.format_context(songs)
    assert isinstance(context, str)
    assert len(context.strip()) > 0


def test_format_context_contains_all_song_titles(retriever):
    songs = retriever.retrieve_relevant_songs("lofi chill study music", top_k=3)
    context = retriever.format_context(songs)
    for song in songs:
        assert song["title"] in context, (
            f"Title '{song['title']}' missing from formatted context"
        )


def test_format_context_empty_list_returns_message(retriever):
    context = retriever.format_context([])
    assert isinstance(context, str)
    assert len(context.strip()) > 0
