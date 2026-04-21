import logging
from pathlib import Path

import pandas as pd

from src.recommender import score_song

logger = logging.getLogger(__name__)

# ── Catalog constants (all values that appear in songs.csv) ──────────────────

_GENRES = {
    "indie pop", "synthwave", "hip-hop",          # multi-word first
    "pop", "lofi", "rock", "ambient", "jazz",
    "r&b", "electronic", "country", "metal", "blues",
}
_MOODS = {
    "melancholic", "nostalgic", "energetic", "romantic", "uplifting",  # longer first
    "happy", "chill", "intense", "relaxed", "focused",
    "moody", "sad", "angry", "groovy",
}

# Free-text energy phrases → float (0–1); longer phrases checked first
_ENERGY_HINTS: dict[str, float] = {
    "high energy": 0.85, "low energy": 0.25, "medium energy": 0.55,
    "energetic": 0.85, "intense": 0.85, "pumped": 0.85,
    "hype": 0.85, "fast": 0.80,
    "moderate": 0.55,
    "mellow": 0.30, "chill": 0.35, "calm": 0.30,
    "relaxed": 0.35, "soft": 0.25, "slow": 0.25,
}

_DECADE_HINTS: dict[str, int] = {
    "early 2000": 2000, "2000s": 2000,
    "early 2010": 2010, "2010s": 2010,
    "early 2020": 2020, "2020s": 2020, "recent": 2020, "new": 2020,
}


# ── Query parser ─────────────────────────────────────────────────────────────

def _parse_query(query: str, known_tags: set[str]) -> dict:
    """Extract structured preferences from a free-text user query."""
    text = query.lower()
    prefs: dict = {}

    # Genre — sorted by length so "indie pop" beats "pop"
    for genre in sorted(_GENRES, key=len, reverse=True):
        if genre in text:
            prefs["favorite_genre"] = genre
            break

    # Mood
    for mood in sorted(_MOODS, key=len, reverse=True):
        if mood in text:
            prefs["favorite_mood"] = mood
            break

    # Energy — multi-word phrases checked before single words
    for phrase in sorted(_ENERGY_HINTS, key=len, reverse=True):
        if phrase in text:
            prefs["target_energy"] = _ENERGY_HINTS[phrase]
            break

    # Decade
    for phrase in sorted(_DECADE_HINTS, key=len, reverse=True):
        if phrase in text:
            prefs["preferred_decade"] = _DECADE_HINTS[phrase]
            break

    # Mood tags — any catalog tag word found verbatim in the query
    matched_tags = [t for t in known_tags if t in text]
    if matched_tags:
        prefs["target_mood_tags"] = matched_tags

    return prefs


# ── SongRetriever ─────────────────────────────────────────────────────────────

class SongRetriever:
    """Retrieval layer for the RAG pipeline.

    Loads the song catalog once on init, then scores and ranks songs against
    free-text user queries using the existing weighted scoring logic.
    """

    _INT_FIELDS   = {"id", "popularity", "release_decade"}
    _FLOAT_FIELDS = {"energy", "tempo_bpm", "valence", "danceability", "acousticness"}

    def __init__(self, csv_path: str | Path) -> None:
        df = pd.read_csv(csv_path)
        self._songs: list[dict] = self._df_to_songs(df)

        # All unique mood-tag tokens across the catalog (used for query matching)
        self._known_tags: set[str] = set()
        for row in self._songs:
            if row.get("mood_tags"):
                self._known_tags.update(row["mood_tags"].split("|"))

        logger.info("SongRetriever loaded %d songs from '%s'", len(self._songs), csv_path)

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve_relevant_songs(self, user_query: str, top_k: int = 5) -> list[dict]:
        """Return the top_k most relevant songs for a free-text query.

        Steps:
          1. Parse the query for genre, mood, energy, decade, and mood-tag hints.
          2. Score every song with score_song() from recommender.py.
          3. Sort by score descending and return the top_k song dicts.
        """
        prefs = _parse_query(user_query, self._known_tags)
        logger.info("Query %r parsed to preferences: %s", user_query, prefs)

        # score_song requires these three keys; use neutral defaults when absent
        scoring_prefs: dict = {
            "favorite_genre": prefs.get("favorite_genre", ""),
            "favorite_mood":  prefs.get("favorite_mood", ""),
            "target_energy":  prefs.get("target_energy", 0.5),
        }
        for optional_key in ("target_popularity", "preferred_decade", "target_mood_tags"):
            if optional_key in prefs:
                scoring_prefs[optional_key] = prefs[optional_key]

        scored: list[tuple[dict, float]] = []
        for song in self._songs:
            score, _ = score_song(scoring_prefs, song)
            scored.append((song, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        matched_count = sum(1 for _, s in scored if s > 0)
        top_summary   = [(s["title"], round(sc, 3)) for s, sc in scored[:top_k]]
        logger.info(
            "%d / %d songs scored above 0; top-%d: %s",
            matched_count, len(scored), top_k, top_summary,
        )

        return [song for song, _ in scored[:top_k]]

    def format_context(self, songs: list[dict]) -> str:
        """Format a list of song dicts into a context block for the LLM prompt."""
        if not songs:
            return "No relevant songs found in the catalog."

        lines = ["Relevant songs from the catalog:\n"]
        for i, s in enumerate(songs, 1):
            lines.append(
                f"{i}. \"{s['title']}\" by {s['artist']}\n"
                f"   Genre: {s['genre']}  |  Mood: {s['mood']}  |  Energy: {s['energy']:.2f}\n"
                f"   Tempo: {s['tempo_bpm']} BPM  |  Valence: {s['valence']:.2f}"
                f"  |  Danceability: {s['danceability']:.2f}"
                f"  |  Acousticness: {s['acousticness']:.2f}\n"
                f"   Popularity: {s['popularity']}  |  Decade: {s['release_decade']}s"
                f"  |  Tags: {s.get('mood_tags') or 'N/A'}\n"
            )
        return "\n".join(lines)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _df_to_songs(self, df: pd.DataFrame) -> list[dict]:
        """Convert a pandas DataFrame to a list of typed dicts matching score_song expectations."""
        songs = []
        for row in df.to_dict(orient="records"):
            for field in self._INT_FIELDS:
                if field in row:
                    row[field] = int(row[field])
            for field in self._FLOAT_FIELDS:
                if field in row:
                    row[field] = float(row[field])
            songs.append(row)
        return songs
