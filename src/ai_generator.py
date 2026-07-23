import logging
import os
import re
import time

from google import genai
from google.genai import types
from dotenv import load_dotenv

from src.model_config import API_KEY_ENV_VAR, MODEL_NAME, MODEL_PROVIDER

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_RETRY_BASE_SECONDS = 2  # wait = 2 ** attempt


class MusicAIAdvisor:
    """Generation layer for the RAG pipeline.

    Calls Gemini (using the latest google-genai SDK) to produce 
    natural-language music recommendations grounded in the song context 
    retrieved by SongRetriever.
    """

    def __init__(self) -> None:
        load_dotenv()
        api_key = os.getenv(API_KEY_ENV_VAR)
        if not api_key:
            raise EnvironmentError(
                f"{API_KEY_ENV_VAR} is not set. "
                "Copy .env.example to .env and add your key."
            )
        
        # Initialize the new SDK client
        self._client = genai.Client(api_key=api_key)
        
        # In the new SDK, system instructions are part of the generate_content config
        self._config = types.GenerateContentConfig(
            system_instruction="You are a music recommendation expert. ONLY recommend songs from the provided catalog below. Do not invent or suggest songs not in the list.",
            temperature=0.7,
        )
        
        logger.info(
            "MusicAIAdvisor initialized with %s model '%s'",
            MODEL_PROVIDER,
            MODEL_NAME,
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def generate_recommendation(
        self, user_query: str, retrieved_songs: list[dict]
    ) -> str:
        """Return a natural-language recommendation grounded in retrieved_songs.

        Falls back to a plain formatted list if the Gemini API call fails.
        """
        user_message = (
            f"Song catalog:\n{self._format_catalog(retrieved_songs)}\n\n"
            f"User request: {user_query}\n\n"
            "Recommend 3–5 songs from the catalog above that best fit the request. "
            "For each song, briefly explain why it fits."
        )

        prompt_length = len(user_message)
        logger.info("Prompt length: %d characters", prompt_length)

        start = time.time()
        try:
            response_text = self._call_with_retry(user_message)
        except Exception as exc:
            elapsed = time.time() - start
            logger.error(
                "Gemini API failed after %.2fs: %s — using fallback", elapsed, exc
            )
            return self._fallback_response(retrieved_songs)

        elapsed = time.time() - start
        logger.info("Gemini responded in %.2fs", elapsed)

        # A blocked or empty candidate makes the SDK return None/"" without raising;
        # treat it as a failure so the fallback engages instead of crashing downstream.
        if not response_text:
            logger.error(
                "Gemini returned an empty/blocked response after %.2fs — using fallback",
                elapsed,
            )
            return self._fallback_response(retrieved_songs)

        return self._validate_response(response_text, retrieved_songs, user_query)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _call_with_retry(self, user_message: str) -> str:
        """Call Gemini with exponential backoff on rate-limit errors."""
        last_exc: Exception | None = None
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                # New SDK call format
                response = self._client.models.generate_content(
                    model=MODEL_NAME,
                    contents=user_message,
                    config=self._config
                )
                return response.text
            except Exception as exc:
                # Check for 429 in the error message or type
                # The new SDK might use different error types, so we check broadly for now
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    last_exc = exc
                    wait = _RETRY_BASE_SECONDS ** attempt
                    logger.warning(
                        "Rate limited (attempt %d/%d) — retrying in %ds",
                        attempt, _MAX_RETRIES, wait,
                    )
                    if attempt < _MAX_RETRIES:
                        time.sleep(wait)
                        continue
                raise exc # Propagate other errors
        raise last_exc  # type: ignore[misc]

    def _validate_response(self, response: str, retrieved_songs: list[dict], user_query: str) -> str:
        """Check that the response only names titles from the retrieved catalog.

        Scans quoted strings in the response text. If a quoted string is not 
        found in the song catalog AND is not one of the song's attributes 
        (genre, mood, tags), it appends a warning.
        """
        catalog_lower = {s["title"].lower() for s in retrieved_songs}
        
        # Collect all valid attributes (genres, moods, tags) to avoid false positives
        attributes_lower = set()
        for s in retrieved_songs:
            attributes_lower.add(s["genre"].lower())
            attributes_lower.add(s["mood"].lower())
            if s.get("mood_tags"):
                for tag in s["mood_tags"].split("|"):
                    attributes_lower.add(tag.strip().lower())

        quoted = set(re.findall(r'"([^"]+)"', response))
        
        # Clean the quoted terms (remove trailing punctuation like periods)
        # and ignore the user's original query if it was quoted in the intro
        unknown = []
        for q in quoted:
            clean_q = q.strip(".,!?;: ").lower()
            if clean_q == user_query.lower():
                continue
            if clean_q not in catalog_lower and clean_q not in attributes_lower:
                unknown.append(q)

        if unknown:
            logger.warning(
                "Validation failed — potential hallucinations: %s",
                sorted(unknown),
            )
            return response + (
                "\n\n[Validation warning: the following quoted term(s) were not in the "
                f"provided catalog and may be hallucinated: {sorted(unknown)}]"
            )

        logger.info(
            "Validation passed — all quoted titles/terms are recognized"
        )
        return response

    def _format_catalog(self, songs: list[dict]) -> str:
        """Compact, numbered song list for the LLM prompt."""
        if not songs:
            return "(no songs retrieved)"
        lines = []
        for i, s in enumerate(songs, 1):
            lines.append(
                f"{i}. \"{s['title']}\" by {s['artist']} "
                f"[{s['genre']}, {s['mood']}, energy {s['energy']:.2f}, "
                f"tags: {s.get('mood_tags') or 'N/A'}]"
            )
        return "\n".join(lines)

    def _fallback_response(self, songs: list[dict]) -> str:
        """Plain-text fallback used when the Gemini API is unavailable."""
        if not songs:
            return "No recommendations available (AI generation unavailable)."
        lines = ["Top matching songs (AI generation unavailable):\n"]
        for i, s in enumerate(songs, 1):
            lines.append(
                f"{i}. \"{s['title']}\" by {s['artist']} — {s['genre']}, {s['mood']}"
            )
        return "\n".join(lines)
