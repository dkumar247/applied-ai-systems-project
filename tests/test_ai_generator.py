"""Tests for the AI generation layer (src/ai_generator.py).

All tests run without a real Gemini API key.
The Gemini client is mocked at construction time; only the non-API helper
methods (_validate_response, _fallback_response) are exercised directly.
"""
from unittest.mock import MagicMock, patch

import pytest

from src.ai_generator import MusicAIAdvisor
from src.model_config import API_KEY_ENV_VAR

_SAMPLE_SONGS = [
    {
        "title": "Midnight Coding",
        "artist": "LoRoom",
        "genre": "lofi",
        "mood": "chill",
        "energy": 0.42,
        "mood_tags": "mellow|studious|dreamy",
    },
    {
        "title": "Library Rain",
        "artist": "Paper Lanterns",
        "genre": "lofi",
        "mood": "chill",
        "energy": 0.35,
        "mood_tags": "peaceful|cozy|rainy",
    },
    {
        "title": "Sunrise City",
        "artist": "Neon Echo",
        "genre": "pop",
        "mood": "happy",
        "energy": 0.82,
        "mood_tags": "euphoric|upbeat|summery",
    },
]


@pytest.fixture
def advisor(monkeypatch):
    """MusicAIAdvisor with a fake key and mocked Gemini client."""
    monkeypatch.setenv(API_KEY_ENV_VAR, "fake-key-for-testing")
    with patch("src.ai_generator.genai") as mock_genai:
        mock_genai.Client.return_value = MagicMock()
        yield MusicAIAdvisor()


# ── Constructor ────────────────────────────────────────────────────────────────

def test_missing_api_key_raises_environment_error(monkeypatch):
    """EnvironmentError must be raised when the API key is not set."""
    monkeypatch.delenv(API_KEY_ENV_VAR, raising=False)
    # Prevent load_dotenv from pulling in a key from a local .env file.
    with patch("src.ai_generator.load_dotenv"):
        with pytest.raises(EnvironmentError, match=API_KEY_ENV_VAR):
            MusicAIAdvisor()


# ── _validate_response ─────────────────────────────────────────────────────────

def test_validate_response_passes_for_catalog_titles(advisor):
    """No warning appended when all quoted titles exist in the retrieved set."""
    response = (
        'I recommend "Midnight Coding" for late-night focus and '
        '"Library Rain" for a cozy study session.'
    )
    result = advisor._validate_response(response, _SAMPLE_SONGS, "study music")
    assert "Validation warning" not in result


def test_validate_response_flags_hallucinated_title(advisor):
    """Validation warning is appended when a quoted title is not in the catalog."""
    response = 'You would love "Phantom Song" — it has a great vibe.'
    result = advisor._validate_response(response, _SAMPLE_SONGS, "study music")
    assert "Validation warning" in result
    assert "Phantom Song" in result


def test_validate_response_flags_only_the_unknown_title(advisor):
    """When a response mixes known and unknown titles, only the unknown one is flagged."""
    response = '"Midnight Coding" is perfect. Also try "Ghost Track".'
    result = advisor._validate_response(response, _SAMPLE_SONGS, "study music")
    warning_section = result.split("Validation warning")[-1]
    assert "Ghost Track" in warning_section
    assert "Midnight Coding" not in warning_section


def test_validate_response_case_insensitive(advisor):
    """Title comparison is case-insensitive; 'MIDNIGHT CODING' should not trigger a warning."""
    response = 'Try "MIDNIGHT CODING" for focus.'
    result = advisor._validate_response(response, _SAMPLE_SONGS, "focus music")
    assert "Validation warning" not in result


# ── _fallback_response ─────────────────────────────────────────────────────────

def test_fallback_response_contains_all_titles(advisor):
    """Fallback must include every song title from the provided list."""
    result = advisor._fallback_response(_SAMPLE_SONGS)
    for song in _SAMPLE_SONGS:
        assert song["title"] in result, (
            f"'{song['title']}' missing from fallback response"
        )


def test_fallback_response_is_non_empty_string(advisor):
    result = advisor._fallback_response(_SAMPLE_SONGS)
    assert isinstance(result, str)
    assert len(result.strip()) > 0


def test_fallback_response_with_empty_catalog(advisor):
    """Empty catalog should still return a non-empty, non-crashing string."""
    result = advisor._fallback_response([])
    assert isinstance(result, str)
    assert len(result.strip()) > 0


# ── generate_recommendation: empty / blocked responses ──────────────────────────

def test_generate_recommendation_falls_back_on_none_response(advisor):
    """A blocked response (Gemini returns text=None) must fall back, not crash."""
    fake_response = MagicMock()
    fake_response.text = None
    advisor._client.models.generate_content.return_value = fake_response

    result = advisor.generate_recommendation("study music", _SAMPLE_SONGS)

    assert isinstance(result, str)
    # Fallback lists every retrieved title.
    for song in _SAMPLE_SONGS:
        assert song["title"] in result


def test_generate_recommendation_falls_back_on_empty_string(advisor):
    """An empty-string response must also fall back to the ranked list."""
    fake_response = MagicMock()
    fake_response.text = ""
    advisor._client.models.generate_content.return_value = fake_response

    result = advisor.generate_recommendation("study music", _SAMPLE_SONGS)

    assert isinstance(result, str)
    assert len(result.strip()) > 0
    assert "Midnight Coding" in result
