"""Retrieval-layer evaluation harness — no API key required.

Runs:
  1. A baseline reliability suite against the retrieval layer
  2. A RAG enhancement comparison showing the effect of the second notes source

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

_ENHANCEMENT_CASES = [
    {
        "description": "Desk-work context from notes source",
        "query": "need something for late-night debugging at my desk",
        "expected_title": "Midnight Coding",
    },
    {
        "description": "Spacey context from notes source",
        "query": "music for stargazing and floating in space",
        "expected_title": "Spacewalk Thoughts",
    },
    {
        "description": "Driving context from notes source",
        "query": "play something for neon-lit highway cruising after midnight",
        "expected_title": "Night Drive Loop",
    },
    {
        "description": "Country storytelling context from notes source",
        "query": "give me a front porch sunset and dusty roads kind of song",
        "expected_title": "Blue Hollow Road",
    },
]


def _fmt(ok: bool, label: str, detail: str = "") -> str:
    status = "PASS" if ok else "FAIL"
    suffix = f"  ({detail})" if detail else ""
    return f"    {status:4}  {label}{suffix}"


def _run_reliability_suite(retriever: SongRetriever) -> tuple[int, int]:
    print()
    print("=" * 60)
    print("  Music Recommender — Retrieval Reliability Evaluation")
    print("=" * 60)
    print(f"  Catalog : {_CSV.name}  ({_CSV.stat().st_size // 1024 + 1} KB)")
    print(f"  Queries : {len(_TEST_CASES)}")
    print()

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

        if case_ok:
            passed_cases += 1

    print("=" * 60)
    print("  RELIABILITY SUMMARY")
    print("=" * 60)
    print(f"  Test cases : {passed_cases} / {len(_TEST_CASES)} passed")
    if passed_cases == len(_TEST_CASES):
        print("  Status     : ALL TESTS PASSED")
    else:
        print(f"  Status     : {len(_TEST_CASES) - passed_cases} case(s) had failures")
        print("  Review the output above for details.")
    print("=" * 60)
    print()

    return passed_cases, len(_TEST_CASES)


def _run_enhancement_suite() -> tuple[int, int]:
    baseline = SongRetriever(_CSV, use_notes=False)
    enhanced = SongRetriever(_CSV, use_notes=True)

    print("=" * 60)
    print("  RAG ENHANCEMENT COMPARISON")
    print("=" * 60)
    print("  Baseline  : structured metadata only")
    print("  Enhanced  : metadata + supplemental song notes")
    print(f"  Queries   : {len(_ENHANCEMENT_CASES)}")
    print()

    baseline_hits = 0
    enhanced_hits = 0

    for i, tc in enumerate(_ENHANCEMENT_CASES, 1):
        print(f"[{i}/{len(_ENHANCEMENT_CASES)}] {tc['description']}")
        print(f'  Query: "{tc["query"]}"')

        baseline_titles = [s["title"] for s in baseline.retrieve_relevant_songs(tc["query"], top_k=3)]
        enhanced_titles = [s["title"] for s in enhanced.retrieve_relevant_songs(tc["query"], top_k=3)]

        baseline_ok = tc["expected_title"] in baseline_titles
        enhanced_ok = tc["expected_title"] in enhanced_titles
        if baseline_ok:
            baseline_hits += 1
        if enhanced_ok:
            enhanced_hits += 1

        print(_fmt(baseline_ok, "Baseline top-3 contains expected song", f"top-3: {baseline_titles}"))
        print(_fmt(enhanced_ok, "Enhanced top-3 contains expected song", f"top-3: {enhanced_titles}"))
        print()

    print("=" * 60)
    print("  ENHANCEMENT SUMMARY")
    print("=" * 60)
    print(f"  Baseline hits : {baseline_hits} / {len(_ENHANCEMENT_CASES)}")
    print(f"  Enhanced hits : {enhanced_hits} / {len(_ENHANCEMENT_CASES)}")
    delta = enhanced_hits - baseline_hits
    if delta > 0:
        print(f"  Improvement   : +{delta} note-driven queries recovered in top-3")
    elif delta == 0:
        print("  Improvement   : no measurable gain on these note-driven queries")
    else:
        print(f"  Improvement   : {delta} fewer hits than baseline")
    print("=" * 60)
    print()

    return enhanced_hits, len(_ENHANCEMENT_CASES)


def run_evaluation() -> int:
    reliability_hits, reliability_total = _run_reliability_suite(SongRetriever(_CSV))
    enhancement_hits, enhancement_total = _run_enhancement_suite()

    return 0 if (
        reliability_hits == reliability_total and enhancement_hits == enhancement_total
    ) else 1


if __name__ == "__main__":
    import sys
    sys.exit(run_evaluation())
