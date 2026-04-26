"""
Music Recommender — entry point.

Usage:
  python -m src.main                 # interactive RAG mode (default)
  python -m src.main --demo          # auto-run 3 example RAG queries
  python -m src.main --classic       # original rule-based demo (no API needed)
"""

import argparse
import logging

from src.model_config import API_KEY_ENV_VAR, rag_label
from tabulate import tabulate
from src.recommender import SCORING_MODES, load_songs, recommend_songs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Demo queries for --demo flag ──────────────────────────────────────────────

DEMO_QUERIES = [
    "I'm feeling chill and want something acoustic for studying",
    "I need high energy workout music to get pumped up",
    "Something nostalgic, maybe from the 90s with a happy vibe",
]

# ── Classic mode profiles (unchanged from original) ──────────────────────────

PROFILES = [
    {
        "label":             "High-Energy Pop",
        "favorite_genre":    "pop",
        "favorite_mood":     "happy",
        "target_energy":     0.9,
        "target_popularity": 75,
        "preferred_decade":  2020,
        "target_mood_tags":  ["euphoric", "upbeat", "pumped"],
    },
    {
        "label":             "Chill Lofi",
        "favorite_genre":    "lofi",
        "favorite_mood":     "chill",
        "target_energy":     0.3,
        "target_popularity": 60,
        "preferred_decade":  2020,
        "target_mood_tags":  ["mellow", "dreamy", "peaceful"],
    },
    {
        "label":             "Deep Intense Rock",
        "favorite_genre":    "rock",
        "favorite_mood":     "intense",
        "target_energy":     0.8,
        "target_popularity": 50,
        "preferred_decade":  2010,
        "target_mood_tags":  ["aggressive", "pumped", "driving"],
    },
    {
        "label":             "Adversarial — High-Energy Sad R&B",
        "favorite_genre":    "r&b",
        "favorite_mood":     "sad",
        "target_energy":     0.9,
        "target_popularity": 65,
        "preferred_decade":  2010,
        "target_mood_tags":  ["melancholic", "longing", "heartfelt"],
    },
]


# ── Classic mode helpers (original, untouched) ────────────────────────────────

def display_table(
    recommendations: list,
    mode: str = "genre-first",
    diversity: bool = False,
) -> None:
    mode_weights  = SCORING_MODES.get(mode, SCORING_MODES["genre-first"])
    mode_label    = (
        f"{mode}  "
        f"(genre ×{mode_weights['genre_w']:.1f} | "
        f"mood ×{mode_weights['mood_w']:.1f} | "
        f"energy ×{mode_weights['energy_w']:.1f})"
    )
    diversity_label = "diversity ON  (repeat penalty −0.5)" if diversity else "diversity OFF"
    print(f"  Mode: {mode_label}   |   {diversity_label}\n")

    rows = []
    for rank, (song, score, reasons) in enumerate(recommendations, start=1):
        reason_lines = "\n".join(f"• {r}" for r in reasons)
        rows.append([
            rank,
            song["title"],
            song["artist"],
            f"{song['genre']}\n{song['mood']}",
            f"{score:.2f}",
            reason_lines,
        ])

    headers = ["#", "Title", "Artist", "Genre / Mood", "Score", "Reasons"]
    print(tabulate(rows, headers=headers, tablefmt="grid"))
    print()


def section(title: str) -> None:
    bar = "═" * 62
    print(f"\n{bar}")
    print(f"  {title}")
    print(f"{bar}\n")


def demo_scoring_modes(songs: list, profile: dict) -> None:
    section(f"SCORING MODE DEMO  ·  {profile['label']}")
    base = {k: v for k, v in profile.items() if k not in
            ("target_popularity", "preferred_decade", "target_mood_tags", "label")}
    for mode in SCORING_MODES:
        recs = recommend_songs(base, songs, k=5, mode=mode, diversity=False)
        display_table(recs, mode=mode, diversity=False)


def demo_diversity(songs: list, profile: dict) -> None:
    section(f"DIVERSITY DEMO  ·  {profile['label']}  (genre-first)")
    base = {k: v for k, v in profile.items() if k not in ("label",)}

    print("  ── Without diversity penalty ──\n")
    recs_plain = recommend_songs(base, songs, k=5, mode="genre-first", diversity=False)
    display_table(recs_plain, mode="genre-first", diversity=False)

    print("  ── With diversity penalty ──\n")
    recs_div = recommend_songs(base, songs, k=5, mode="genre-first", diversity=True)
    display_table(recs_div, mode="genre-first", diversity=True)


def full_run(songs: list) -> None:
    section("FULL PROFILE RUNS  (genre-first | diversity ON | all features active)")
    for profile in PROFILES:
        label = profile["label"]
        prefs = {k: v for k, v in profile.items() if k != "label"}
        print(f"  ▶  {label}\n")
        recs = recommend_songs(prefs, songs, k=5, mode="genre-first", diversity=True)
        display_table(recs, mode="genre-first", diversity=True)


def classic_demo() -> None:
    """Original rule-based demo — no API key required."""
    songs = load_songs("data/songs.csv")
    demo_scoring_modes(songs, PROFILES[0])
    demo_diversity(songs, PROFILES[0])
    full_run(songs)


# ── RAG mode helpers ──────────────────────────────────────────────────────────

def _divider(label: str = "", width: int = 62) -> None:
    if label:
        print(f"\n  {'─' * 4}  {label}  {'─' * max(0, width - len(label) - 8)}")
    else:
        print("  " + "─" * width)


def _display_rag_result(result: dict) -> None:
    """Print a single RAG pipeline result."""
    meta = result["metadata"]

    _divider("AI Recommendation")
    print()
    print(result["ai_recommendation"])

    _divider(f"Retrieved Songs  ({meta['songs_retrieved_count']} songs)")
    print()
    for i, song in enumerate(result["retrieved_songs"], 1):
        print(
            f"  {i}. \"{song['title']}\" by {song['artist']}"
            f"  [{song['genre']}, {song['mood']}, energy {song['energy']:.2f}]"
        )

    print()
    print(
        f"  Retrieval: {meta['retrieval_time_ms']:.0f}ms  |  "
        f"Generation: {meta['generation_time_ms']:.0f}ms  |  "
        f"Model: {meta['model_used']}"
    )
    print()


def interactive_mode() -> None:
    """Default mode: prompt the user and run the RAG pipeline once."""
    from src.rag_pipeline import MusicRAGPipeline

    print(f"\n  Music Recommender  ({rag_label()})")
    print("  Describe your mood, genre, energy level, or what you're doing.\n")

    query = input("  What are you looking for? -> ").strip()
    if not query:
        print("  No input provided. Exiting.")
        return

    print("\n  Retrieving and generating...\n")
    pipeline = MusicRAGPipeline()
    result = pipeline.recommend(query)
    _display_rag_result(result)


def demo_mode() -> None:
    """Auto-run DEMO_QUERIES through the RAG pipeline."""
    from src.rag_pipeline import MusicRAGPipeline

    pipeline = MusicRAGPipeline()

    bar = "═" * 62
    for i, query in enumerate(DEMO_QUERIES, 1):
        print(f"\n{bar}")
        print(f"  Demo {i}/{len(DEMO_QUERIES)}: {query}")
        print(f"{bar}")
        result = pipeline.recommend(query)
        _display_rag_result(result)


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Music Recommender — {rag_label()}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "  (no flags)   interactive RAG mode — enter your own query\n"
            "  --demo       auto-run 3 example RAG queries\n"
            "  --classic    original rule-based demo (no API key required)"
        ),
    )
    parser.add_argument(
        "--classic",
        action="store_true",
        help=f"run original rule-based demo (no {API_KEY_ENV_VAR} needed)",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="auto-run 3 example queries through the RAG pipeline",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.classic:
        classic_demo()
    elif args.demo:
        demo_mode()
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
