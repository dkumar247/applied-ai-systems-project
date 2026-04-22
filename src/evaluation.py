"""Retrieval-layer evaluation harness — no API key required.

Runs 8 test queries through the retrieval layer and checks:
  1. Got results?      — did the retriever return any songs?
  2. Genre relevance   — does the expected genre appear in the top-3 results?
  3. Mood relevance    — does the expected mood appear in the top-3 results?
  4. Consistency       — does the same query return the same results twice?

Usage:
    python -m src.evaluation
"""
from pathlib import Path

from src.rag_engine import SongRetriever

_CSV = Path(__file__).parent.parent / "data" / "songs.csv"

_TEST_CASES = [
    {
        "description": "Chill lofi study session",
        "query": "chill lofi music for studying",
        "expected_genre": "lofi",
        "expected_mood": "chill",
    },
    {
        "description": "High-energy rock workout",
        "query": "high energy rock music for working out",
        "expected_genre": "rock",
        "expected_mood": "intense",
    },
    {
        "description": "Nostalgic 2000s country",
        "query": "nostalgic country music from the 2000s",
        "expected_genre": "country",
        "expected_mood": "nostalgic",
    },
    {
        "description": "Happy summer pop",
        "query": "happy pop music for a summer party",
        "expected_genre": "pop",
        "expected_mood": "happy",
    },
    {
        "description": "Romantic R&B slow jam",
        "query": "romantic r&b slow and warm music",
        "expected_genre": "r&b",
        "expected_mood": "romantic",
    },
    {
        "description": "Energetic electronic club",
        "query": "energetic electronic club music",
        "expected_genre": "electronic",
        "expected_mood": "energetic",
    },
    {
        "description": "Ambient chill meditation",
        "query": "ambient chill music for meditation",
        "expected_genre": "ambient",
        "expected_mood": "chill",
    },
    {
        "description": "Blues groovy soulful vibes",
        "query": "blues groovy soulful laid-back music",
        "expected_genre": "blues",
        "expected_mood": "groovy",
    },
]


def _fmt(ok: bool, label: str, detail: str = "") -> str:
    status = "PASS" if ok else "FAIL"
    suffix = f"  ({detail})" if detail else ""
    return f"    {status:4}  {label}{suffix}"


def run_evaluation() -> int:
    retriever = SongRetriever(_CSV)

    print()
    print("=" * 60)
    print("  Music Recommender — Retrieval Layer Evaluation")
    print("=" * 60)
    print(f"  Catalog : {_CSV.name}  ({_CSV.stat().st_size // 1024 + 1} KB)")
    print(f"  Queries : {len(_TEST_CASES)}")
    print()

    total_cases = 0
    passed_cases = 0

    for i, tc in enumerate(_TEST_CASES, 1):
        print(f"[{i}/{len(_TEST_CASES)}] {tc['description']}")
        print(f'  Query: "{tc["query"]}"')

        results: list[tuple[bool, str]] = []

        # ── Check 1: got results? ──────────────────────────────────────────
        songs1 = retriever.retrieve_relevant_songs(tc["query"], top_k=5)
        ok1 = bool(songs1)
        results.append((ok1, _fmt(ok1, "Got results", f"{len(songs1)} songs retrieved")))

        # ── Check 2: genre relevance ───────────────────────────────────────
        top3_genres = [s["genre"] for s in songs1[:3]]
        ok2 = tc["expected_genre"] in top3_genres
        results.append((
            ok2,
            _fmt(ok2, f"Genre relevance  ({tc['expected_genre']} in top-3)",
                 f"top-3 genres: {top3_genres}"),
        ))

        # ── Check 3: mood relevance ────────────────────────────────────────
        top3_moods = [s["mood"] for s in songs1[:3]]
        ok3 = tc["expected_mood"] in top3_moods
        results.append((
            ok3,
            _fmt(ok3, f"Mood relevance   ({tc['expected_mood']} in top-3)",
                 f"top-3 moods: {top3_moods}"),
        ))

        # ── Check 4: consistency ───────────────────────────────────────────
        songs2 = retriever.retrieve_relevant_songs(tc["query"], top_k=5)
        titles1 = [s["title"] for s in songs1]
        titles2 = [s["title"] for s in songs2]
        ok4 = titles1 == titles2
        results.append((ok4, _fmt(ok4, "Consistency      (same results on 2nd run)")))

        for _, line in results:
            print(line)

        checks_passed = sum(1 for ok, _ in results if ok)
        case_ok = checks_passed == len(results)
        status_label = "PASSED" if case_ok else f"PARTIAL ({checks_passed}/{len(results)} checks)"
        print(f"  → {status_label}")
        print()

        total_cases += 1
        if case_ok:
            passed_cases += 1

    # ── Summary ────────────────────────────────────────────────────────────────
    print("=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(f"  Test cases : {passed_cases} / {total_cases} passed")
    total_checks = total_cases * 4
    # Individual check pass count can't be summed without refactoring, but we
    # report it at the case level for readability.
    if passed_cases == total_cases:
        print("  Status     : ALL TESTS PASSED")
    else:
        print(f"  Status     : {total_cases - passed_cases} case(s) had failures")
        print("  Review the output above for details.")
    print("=" * 60)
    print()

    return 0 if passed_cases == total_cases else 1


if __name__ == "__main__":
    import sys
    sys.exit(run_evaluation())
