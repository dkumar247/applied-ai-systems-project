import logging
import re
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

_DEFAULT_NOTES_CSV = Path(__file__).parent.parent / "data" / "song_notes.csv"
_STOPWORDS = {
    "a", "an", "and", "are", "at", "by", "for", "from", "i", "in", "into",
    "is", "it", "late", "like", "me", "my", "of", "on", "or", "something",
    "the", "to", "want", "with",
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


def _tokenize(text: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 2 and token not in _STOPWORDS
    }


# ── SongRetriever ─────────────────────────────────────────────────────────────

class SongRetriever:
    """Retrieval layer for the RAG pipeline.

    Loads the song catalog once on init, then scores and ranks songs against
    free-text user queries using the existing weighted scoring logic.
    """

    _INT_FIELDS   = {"id", "popularity", "release_decade"}
    _FLOAT_FIELDS = {"energy", "tempo_bpm", "valence", "danceability", "acousticness"}

    def __init__(
        self,
        csv_path: str | Path,
        notes_path: str | Path = _DEFAULT_NOTES_CSV,
        use_notes: bool = True,
    ) -> None:
        df = pd.read_csv(csv_path)
        self._songs: list[dict] = self._df_to_songs(df)
        self._use_notes = use_notes
        self._notes_path = Path(notes_path)

        # All unique mood-tag tokens across the catalog (used for query matching)
        self._known_tags: set[str] = set()
        for row in self._songs:
            if row.get("mood_tags"):
                self._known_tags.update(row["mood_tags"].split("|"))

        self._notes_by_id: dict[int, str] = {}
        self._note_tokens_by_id: dict[int, set[str]] = {}
        if self._use_notes and self._notes_path.exists():
            notes_df = pd.read_csv(self._notes_path)
            for row in notes_df.to_dict(orient="records"):
                song_id = int(row["id"])
                description = str(row["description"]).strip()
                self._notes_by_id[song_id] = description
                self._note_tokens_by_id[song_id] = _tokenize(description)
        elif self._use_notes:
            logger.warning("Notes source '%s' not found; continuing without note scoring", self._notes_path)

        logger.info(
            "SongRetriever loaded %d songs from '%s' (notes enabled: %s, note rows: %d)",
            len(self._songs),
            csv_path,
            self._use_notes,
            len(self._notes_by_id),
        )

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

        query_tokens = _tokenize(user_query)
        scored: list[tuple[dict, float]] = []
        for song in self._songs:
            score, _ = score_song(scoring_prefs, song)
            score += self._note_overlap_score(song["id"], query_tokens)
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

    def _note_overlap_score(self, song_id: int, query_tokens: set[str]) -> float:
        """Score overlap between the query and the supplemental song notes source."""
        if not self._use_notes or not query_tokens:
            return 0.0

        note_tokens = self._note_tokens_by_id.get(song_id)
        if not note_tokens:
            return 0.0

        matches = query_tokens & note_tokens
        if not matches:
            return 0.0

        # Small, capped bonus so note retrieval helps vague queries without
        # overwhelming the original structured scoring.
        return min(len(matches) * 0.45, 1.35)
