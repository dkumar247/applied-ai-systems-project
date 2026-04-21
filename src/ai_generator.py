import logging
import os
import re
import time

import anthropic
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

_MODEL = "claude-sonnet-4-20250514"
_MAX_RETRIES = 3
_RETRY_BASE_SECONDS = 2  # wait = 2 ** attempt


class MusicAIAdvisor:
    """Generation layer for the RAG pipeline.

    Calls Claude to produce natural-language music recommendations grounded
    in the song context retrieved by SongRetriever.
    """

    def __init__(self) -> None:
        load_dotenv()
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY is not set. "
                "Copy .env.example to .env and add your key."
            )
        # max_retries=0 so our explicit retry loop stays in control
        self._client = anthropic.Anthropic(api_key=api_key, max_retries=0)
        logger.info("MusicAIAdvisor initialized with model '%s'", _MODEL)

    # ── Public API ─────────────────────────────────────────────────────────────

    def generate_recommendation(
        self, user_query: str, retrieved_songs: list[dict]
    ) -> str:
        """Return a natural-language recommendation grounded in retrieved_songs.

        Falls back to a plain formatted list if the Claude API call fails.
        """
        system_prompt = (
            "You are a music recommendation expert. "
            "ONLY recommend songs from the provided catalog below. "
            "Do not invent or suggest songs not in the list."
        )
        user_message = (
            f"Song catalog:\n{self._format_catalog(retrieved_songs)}\n\n"
            f"User request: {user_query}\n\n"
            "Recommend 3–5 songs from the catalog above that best fit the request. "
            "For each song, briefly explain why it fits."
        )

        prompt_length = len(system_prompt) + len(user_message)
        logger.info("Prompt length: %d characters", prompt_length)

        start = time.time()
        try:
            response_text = self._call_with_retry(system_prompt, user_message)
        except anthropic.APIError as exc:
            elapsed = time.time() - start
            logger.error(
                "Claude API failed after %.2fs: %s — using fallback", elapsed, exc
            )
            return self._fallback_response(retrieved_songs)

        elapsed = time.time() - start
        logger.info("Claude responded in %.2fs", elapsed)

        return self._validate_response(response_text, retrieved_songs)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _call_with_retry(self, system_prompt: str, user_message: str) -> str:
        """Call Claude with exponential backoff on rate-limit errors."""
        last_exc: anthropic.RateLimitError | None = None
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                message = self._client.messages.create(
                    model=_MODEL,
                    max_tokens=1024,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_message}],
                )
                return message.content[0].text
            except anthropic.RateLimitError as exc:
                last_exc = exc
                wait = _RETRY_BASE_SECONDS ** attempt
                logger.warning(
                    "Rate limited (attempt %d/%d) — retrying in %ds",
                    attempt, _MAX_RETRIES, wait,
                )
                if attempt < _MAX_RETRIES:
                    time.sleep(wait)
            # All other APIError subclasses propagate immediately (no retry)
        raise last_exc  # type: ignore[misc]

    def _validate_response(self, response: str, retrieved_songs: list[dict]) -> str:
        """Check that the response only names titles from the retrieved catalog.

        Scans quoted strings in the response text. If any quoted title is not
        found in the catalog, appends a warning rather than silently dropping it.
        """
        catalog_lower = {s["title"].lower() for s in retrieved_songs}
        quoted = set(re.findall(r'"([^"]+)"', response))
        unknown = {q for q in quoted if q.lower() not in catalog_lower}

        if unknown:
            logger.warning(
                "Validation failed — titles not in retrieved catalog: %s",
                sorted(unknown),
            )
            return response + (
                "\n\n[Validation warning: the following title(s) were not in the "
                f"provided catalog and may be hallucinated: {sorted(unknown)}]"
            )

        logger.info(
            "Validation passed — all quoted titles are in the retrieved catalog"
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
        """Plain-text fallback used when the Claude API is unavailable."""
        if not songs:
            return "No recommendations available (AI generation unavailable)."
        lines = ["Top matching songs (AI generation unavailable):\n"]
        for i, s in enumerate(songs, 1):
            lines.append(
                f"{i}. \"{s['title']}\" by {s['artist']} — {s['genre']}, {s['mood']}"
            )
        return "\n".join(lines)
