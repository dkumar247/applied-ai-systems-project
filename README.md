# AI Music Recommender — RAG-Powered Upgrade

**Course:** AI110 | Foundations of AI Engineering — CodePath, Spring 2026

---

## Project Summary

This project extends the **Music Recommender Simulation** originally built in Modules 1–3 of AI110. The original version used a rule-based weighted scoring engine to match songs against user profiles. This upgraded version adds a full **Retrieval-Augmented Generation (RAG)** pipeline: natural-language queries are parsed into structured preferences, the best-matching songs are retrieved from a 18-song catalog, and Google Gemini 2.5 Flash generates a personalized explanation of why each recommendation fits.

The result is a system that combines the transparency of content-based filtering with the fluency of a large language model — and includes a Streamlit web UI, CLI demo mode, and guardrails to prevent hallucinated song titles.

---

## Architecture Overview

The system follows a classic RAG pattern: retrieve first, then generate. User input flows through a keyword-based query parser, a weighted song retriever (reusing the original scoring logic), a context formatter, and finally Gemini — which is constrained by a system prompt to only recommend songs that were actually retrieved. A dashed fallback path returns a plain ranked list if the API is unavailable.

![System Architecture](assets/system_diagram.png)

| Component | File | Role |
| --- | --- | --- |
| Query Parser | `src/rag_engine.py` | Extracts genre, mood, energy, decade, tags from free-text query |
| Song Retriever | `src/rag_engine.py` | Scores all 18 songs using original recommender logic; returns top 5 |
| Context Formatter | `src/rag_engine.py` | Formats retrieved songs into numbered LLM-ready text |
| AI Generator | `src/ai_generator.py` | Calls Gemini 2.5 Flash; retries on rate limits; validates response |
| RAG Pipeline | `src/rag_pipeline.py` | Orchestrates retrieval + generation; records timing metadata |
| CLI | `src/main.py` | Interactive, `--demo`, and `--classic` (no API key needed) modes |
| Web UI | `src/app.py` | Streamlit app with example queries, retrieval details, and catalog sidebar |

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/dkumar247/applied-ai-systems-project.git
cd applied-ai-systems-project
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
.venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your API key

```bash
cp .env.example .env
```

Open `.env` and replace the placeholder with your key:

```
GEMINI_API_KEY=your_actual_key_here
```

**Get a free Gemini API key:** [https://aistudio.google.com/apikey](https://aistudio.google.com/apikey)
No billing required — the free tier is sufficient for this project.

### 5. Run the app

**Web UI (recommended):**
```bash
streamlit run src/app.py
```

**CLI — interactive mode:**
```bash
python -m src.main
```

**CLI — run 3 demo queries automatically:**
```bash
python -m src.main --demo
```

**CLI — original rule-based recommender (no API key needed):**
```bash
python -m src.main --classic
```

### 6. Run tests

```bash
pytest
```

---

## Sample Interactions

> These will be filled with real outputs once tested against the live API. Placeholders are shown below.

---

**Query:** `"I'm feeling chill and want something acoustic for studying"`

**Retrieved Songs:** *(placeholder — top 5 songs scored for chill/acoustic/low-energy)*

**AI Recommendation:** *(placeholder — Gemini explanation of why each retrieved song fits the study session vibe)*

---

**Query:** `"High energy workout music to get pumped up"`

**Retrieved Songs:** *(placeholder — top 5 songs scored for high energy/intense mood)*

**AI Recommendation:** *(placeholder — Gemini explanation emphasizing tempo, energy, and danceability)*

---

**Query:** `"Something nostalgic from the 90s with a happy vibe"`

**Retrieved Songs:** *(placeholder — top 5 songs filtered for nostalgic/happy mood and 1990s decade)*

**AI Recommendation:** *(placeholder — Gemini explanation noting decade, valence, and mood tags)*

---

## Design Decisions

### Why RAG?

A pure LLM approach would hallucinate song titles not in the catalog. A pure rule-based approach (the original system) returns results but can't explain them in natural language. RAG combines both: the retriever ensures all suggestions are real catalog entries, and the LLM turns a ranked list into a coherent, personalized recommendation. The system prompt explicitly instructs Gemini to only mention songs from the provided context, and a post-generation validation step flags any quoted titles not found in the retrieved set.

### Why Gemini Flash (free tier)?

This is a course project. Gemini Flash via Google AI Studio has no cost barrier for students — no billing setup, no credit card. The quality is more than sufficient for a 5-song recommendation task with a short context window. The architecture is model-agnostic: swapping in a different LLM requires only changing `src/ai_generator.py`.

### Keyword matching vs. embeddings for retrieval

The retriever uses keyword matching (parsing genre, mood, energy, decade, tags from the query) rather than semantic embeddings. This was a deliberate choice for explainability and simplicity — the scoring logic is the same weighted formula from the original project, so the RAG layer builds directly on prior work rather than replacing it. The trade-off is brittle parsing: a query phrased unusually may not extract the right preferences. Embedding-based retrieval would generalize better but would add a vector store dependency and obscure the scoring logic.

### 18-song catalog limitation

The catalog is intentionally small — it was built for the original classroom simulation. This means some queries return thin results (e.g., a rock fan gets at most one genre-matched song). The architecture would scale to a larger catalog without code changes; the CSV is the only data source.

---

## Testing Summary

The project has three pytest test files and a standalone evaluation harness, all runnable without a Gemini API key.

### pytest results — 31 tests, 0 failures

```
platform darwin -- Python 3.14.2, pytest-9.0.3
collected 31 items

tests/test_ai_generator.py::test_missing_api_key_raises_environment_error PASSED
tests/test_ai_generator.py::test_validate_response_passes_for_catalog_titles PASSED
tests/test_ai_generator.py::test_validate_response_flags_hallucinated_title  PASSED
tests/test_ai_generator.py::test_validate_response_flags_only_the_unknown_title PASSED
tests/test_ai_generator.py::test_validate_response_case_insensitive          PASSED
tests/test_ai_generator.py::test_fallback_response_contains_all_titles       PASSED
tests/test_ai_generator.py::test_fallback_response_is_non_empty_string       PASSED
tests/test_ai_generator.py::test_fallback_response_with_empty_catalog        PASSED
tests/test_rag_engine.py::test_retrieve_returns_results                      PASSED
tests/test_rag_engine.py::test_retrieve_respects_top_k_of_three              PASSED
tests/test_rag_engine.py::test_retrieve_respects_top_k_of_one                PASSED
tests/test_rag_engine.py::test_results_ranked_genre_matched_songs_first      PASSED
tests/test_rag_engine.py::test_genre_query_surfaces_expected_genre           PASSED
tests/test_rag_engine.py::test_mood_query_surfaces_expected_mood             PASSED
tests/test_rag_engine.py::test_rock_query_returns_rock_as_top_result         PASSED
tests/test_rag_engine.py::test_empty_query_does_not_crash                    PASSED
tests/test_rag_engine.py::test_gibberish_query_does_not_crash                PASSED
tests/test_rag_engine.py::test_top_k_larger_than_catalog_returns_full_catalog PASSED
tests/test_rag_engine.py::test_format_context_returns_non_empty_string       PASSED
tests/test_rag_engine.py::test_format_context_contains_all_song_titles       PASSED
tests/test_rag_engine.py::test_format_context_empty_list_returns_message     PASSED
tests/test_rag_pipeline.py::test_pipeline_initializes_without_error          PASSED
tests/test_rag_pipeline.py::test_recommend_returns_all_required_keys         PASSED
tests/test_rag_pipeline.py::test_recommend_preserves_original_query          PASSED
tests/test_rag_pipeline.py::test_recommend_retrieves_correct_count_by_default PASSED
tests/test_rag_pipeline.py::test_recommend_respects_top_k_parameter          PASSED
tests/test_rag_pipeline.py::test_recommend_metadata_contains_timing_fields   PASSED
tests/test_rag_pipeline.py::test_recommend_ai_recommendation_matches_mock_output PASSED
tests/test_rag_pipeline.py::test_recommend_retrieved_songs_are_dicts_with_title PASSED
tests/test_recommender.py::test_recommend_returns_songs_sorted_by_score      PASSED
tests/test_recommender.py::test_explain_recommendation_returns_non_empty_string PASSED

31 passed, 1 warning in 5.54s
```

### What each test file covers

| File | Tests | What it verifies |
| --- | --- | --- |
| `tests/test_rag_engine.py` | 13 | Retrieval results, ranking order, genre/mood relevance, edge cases (empty query, gibberish, top_k > catalog), `format_context` output |
| `tests/test_ai_generator.py` | 8 | Missing API key error, guardrail validation (passing and failing cases), case-insensitive title matching, fallback response with full/empty catalog |
| `tests/test_rag_pipeline.py` | 8 | Pipeline initialization, all 4 required output keys, query preservation, `top_k` parameter, timing fields in metadata |
| `tests/test_recommender.py` | 2 | Original rule-based scorer (carried over from Modules 1–3) |

### Evaluation harness — 8/8 test cases passed

`src/evaluation.py` runs 8 natural-language queries through the retrieval layer only (no API key needed) and checks four properties per query:

| Query | Genre correct | Mood correct | Consistent |
| --- | --- | --- | --- |
| "chill lofi music for studying" | lofi ✓ | chill ✓ | ✓ |
| "high energy rock music for working out" | rock ✓ | intense ✓ | ✓ |
| "nostalgic country music from the 2000s" | country ✓ | nostalgic ✓ | ✓ |
| "happy pop music for a summer party" | pop ✓ | happy ✓ | ✓ |
| "romantic r&b slow and warm music" | r&b ✓ | romantic ✓ | ✓ |
| "energetic electronic club music" | electronic ✓ | energetic ✓ | ✓ |
| "ambient chill music for meditation" | ambient ✓ | chill ✓ | ✓ |
| "blues groovy soulful laid-back music" | blues ✓ | groovy ✓ | ✓ |

Run the harness yourself: `python -m src.evaluation`

---

## Reflection

The upgrade from the original rule-based recommender to a RAG pipeline made the system much easier to interact with. Users can now describe a feeling or activity in natural language instead of filling a structured profile, and the model can explain the recommendations in a way that feels more human. The retrieval layer still does the real grounding work, though. The best part of the project is that it keeps the transparency of the original scorer while making the experience feel more conversational.

The testing work also made the system's limits much clearer. The retrieval layer is deterministic and stable, but it inherits the same biases as the original weighted formula. Genre has a stronger weight than mood, so the system tends to stay inside the user's stated genre even when another song may better match the actual vibe. The evaluation harness showed this especially clearly for underrepresented genres like rock and blues, where the single genre match appears first and the rest of the list is filled by energy-near songs from other genres.

The main ethical issue is that the generated explanation can make the recommendations sound smarter and more personalized than the underlying retrieval really is. The model's wording is fluent, but the ranking still comes from a small hand-built catalog with brittle keyword matching. That means the system can reinforce narrow taste buckets, create a mild filter-bubble effect, and hide catalog imbalance behind polished language. Keeping the retrieved songs visible in the UI and documenting the scoring tradeoffs are important parts of making the system more honest.

If this were extended beyond a classroom project, the next improvements would be a larger and more balanced catalog, embedding-based retrieval instead of exact keyword matching, and a real feedback loop from users. Those changes would make the system less brittle and reduce the gap between what the explanation sounds like and what the underlying data can truly support.

---

## Project Structure

```
applied-ai-systems-project/
├── assets/
│   ├── system_diagram.mmd     # Mermaid source for architecture diagram
│   └── system_diagram.png     # Rendered architecture diagram
├── data/
│   └── songs.csv              # 18-song catalog, 13 attributes
├── src/
│   ├── recommender.py         # Original rule-based scoring engine (Modules 1–3)
│   ├── rag_engine.py          # Query parser + song retriever + context formatter
│   ├── ai_generator.py        # Gemini API integration, retries, guardrails, fallback
│   ├── rag_pipeline.py        # Orchestrates retrieval + generation with timing
│   ├── main.py                # CLI entry point (interactive / --demo / --classic)
│   ├── app.py                 # Streamlit web UI
│   └── evaluation.py          # Retrieval evaluation harness (no API key needed)
├── tests/
│   ├── test_recommender.py    # Original rule-based scorer tests (Modules 1–3)
│   ├── test_rag_engine.py     # Retrieval layer tests (13 tests)
│   ├── test_ai_generator.py   # Generation layer tests, Gemini mocked (8 tests)
│   └── test_rag_pipeline.py   # Pipeline orchestrator tests, Gemini mocked (8 tests)
├── .env.example               # API key template
├── model_card.md              # Bias analysis and limitations
├── pytest.ini                 # Test discovery config
└── requirements.txt           # Python dependencies
```

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11+ |
| AI Model | Google Gemini 2.5 Flash (`google-genai`) |
| Web UI | Streamlit |
| Data | pandas, CSV |
| Formatting | tabulate |
| Testing | pytest |
| Config | python-dotenv |

---

## Related Documents

- [Model Card](model_card.md) — bias analysis, limitations, and intended use
