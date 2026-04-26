"""Tests for the RAG pipeline orchestrator (src/rag_pipeline.py).

The Gemini client is mocked so no API key is required.
The SongRetriever is exercised against the real songs.csv.
"""
from unittest.mock import MagicMock, patch

import pytest

from src.model_config import API_KEY_ENV_VAR, MODEL_NAME, MODEL_PROVIDER
from src.rag_pipeline import MusicRAGPipeline


@pytest.fixture
def pipeline(monkeypatch):
    """MusicRAGPipeline with a mocked Gemini client and real song catalog."""
    monkeypatch.setenv(API_KEY_ENV_VAR, "fake-key-for-pipeline-tests")
    with patch("src.ai_generator.genai") as mock_genai:
        mock_genai.Client.return_value = MagicMock()
        yield MusicRAGPipeline()


# ── Initialization ─────────────────────────────────────────────────────────────

def test_pipeline_initializes_without_error(pipeline):
    assert pipeline is not None
    assert pipeline._retriever is not None
    assert pipeline._advisor is not None


# ── recommend() output contract ────────────────────────────────────────────────

def test_recommend_returns_all_required_keys(pipeline):
    """Result dict must contain the four keys documented in rag_pipeline.py."""
    with patch.object(
        pipeline._advisor, "generate_recommendation", return_value="Mocked output"
    ):
        result = pipeline.recommend("chill lofi music for studying")

    assert "query" in result
    assert "retrieved_songs" in result
    assert "ai_recommendation" in result
    assert "metadata" in result


def test_recommend_preserves_original_query(pipeline):
    query = "high energy workout music"
    with patch.object(pipeline._advisor, "generate_recommendation", return_value="ok"):
        result = pipeline.recommend(query)
    assert result["query"] == query


def test_recommend_retrieves_correct_count_by_default(pipeline):
    with patch.object(pipeline._advisor, "generate_recommendation", return_value="ok"):
        result = pipeline.recommend("pop music")
    assert result["metadata"]["songs_retrieved_count"] == 5
    assert len(result["retrieved_songs"]) == 5


def test_recommend_respects_top_k_parameter(pipeline):
    with patch.object(pipeline._advisor, "generate_recommendation", return_value="ok"):
        result = pipeline.recommend("chill music", top_k=3)
    assert result["metadata"]["songs_retrieved_count"] == 3
    assert len(result["retrieved_songs"]) == 3


def test_recommend_metadata_contains_timing_fields(pipeline):
    with patch.object(pipeline._advisor, "generate_recommendation", return_value="ok"):
        result = pipeline.recommend("ambient music")
    meta = result["metadata"]
    assert "retrieval_time_ms" in meta
    assert "generation_time_ms" in meta
    assert "model_used" in meta
    assert "model_provider" in meta
    assert meta["retrieval_time_ms"] >= 0
    assert meta["generation_time_ms"] >= 0
    assert meta["model_used"] == MODEL_NAME
    assert meta["model_provider"] == MODEL_PROVIDER


def test_recommend_ai_recommendation_matches_mock_output(pipeline):
    expected = "This is a mocked recommendation response."
    with patch.object(
        pipeline._advisor, "generate_recommendation", return_value=expected
    ):
        result = pipeline.recommend("rock music")
    assert result["ai_recommendation"] == expected


def test_recommend_retrieved_songs_are_dicts_with_title(pipeline):
    with patch.object(pipeline._advisor, "generate_recommendation", return_value="ok"):
        result = pipeline.recommend("lofi music")
    for song in result["retrieved_songs"]:
        assert isinstance(song, dict)
        assert "title" in song
        assert "genre" in song
        assert "mood" in song
