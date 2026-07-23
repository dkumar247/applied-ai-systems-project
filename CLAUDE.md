# CLAUDE.md

Guidance for developers and AI agents working in this repository.

## What this is

A **Retrieval-Augmented Generation (RAG) music recommender** built for CodePath AI110.
A free-text query is parsed into structured preferences, the best-matching songs are
retrieved from an 18-song CSV catalog using a weighted keyword scorer, and Google
**Gemini 2.5 Flash** generates a natural-language explanation constrained to the
retrieved songs. It extends an earlier rule-based recommender (the `--classic` path),
which is preserved intact.

## Commands

The project runs in a virtualenv at `.venv` (Python 3.11+, developed/tested on 3.14).

```bash
# Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then add GEMINI_API_KEY

# Run
streamlit run src/app.py        # web UI
python -m src.main              # interactive CLI (needs API key)
python -m src.main --demo       # 3 example RAG queries (needs API key)
python -m src.main --classic    # original rule-based demo (NO API key)

# Verify
pytest                          # 33 tests, no API key needed (Gemini is mocked)
python -m src.evaluation        # retrieval eval harness, no API key needed
```

An API key is only required for the live generation path (interactive/`--demo`/Streamlit).
`--classic`, `pytest`, and `src.evaluation` all run offline.

## Architecture

Data flow: **query → parse → retrieve (score all 18 songs) → format into prompt → Gemini → validate → output**, with a fallback ranked list if the API fails.

| Stage | File | Notes |
| --- | --- | --- |
| Query parse + retrieve | `src/rag_engine.py` | `_parse_query` extracts genre/mood/energy/decade/tags; `SongRetriever.retrieve_relevant_songs` scores every song and returns top-k |
| Shared scoring core | `src/recommender.py` | `score_song` (genre +2.0, mood +1.0, energy proximity, plus popularity/decade/tag bonuses). Reused by **both** the RAG retriever and `--classic` mode |
| Prompt formatting + generation | `src/ai_generator.py` | `_format_catalog` builds the catalog block sent to Gemini; `_call_with_retry` does exponential backoff on 429; `_validate_response` flags quoted non-catalog titles; `_fallback_response` on failure |
| Orchestration | `src/rag_pipeline.py` | `MusicRAGPipeline.recommend()` wires retriever + advisor and records timing metadata |
| CLI | `src/main.py` | interactive / `--demo` / `--classic`; defers the API import so `--classic` needs no key |
| Web UI | `src/app.py` | Streamlit; caches the pipeline, shows retrieval details, warns (doesn't crash) if the key is missing |
| Config | `src/model_config.py` | `MODEL_NAME`, `MODEL_PROVIDER`, `API_KEY_ENV_VAR` — change the model here |
| Eval harness | `src/evaluation.py` | reliability suite + baseline-vs-notes enhancement comparison |

Data lives in `data/songs.csv` (catalog) and `data/song_notes.csv` (supplemental
natural-language descriptions used for a capped token-overlap retrieval bonus).

## Conventions & gotchas

- **The model provider is centralized in `src/model_config.py`.** Swap LLMs by changing
  `MODEL_NAME` / `MODEL_PROVIDER` / `API_KEY_ENV_VAR` and the client call in
  `src/ai_generator.py` — nothing else hard-codes the model.
- **Retrieval is lexical, not semantic.** Genre/mood/tag matching is exact-substring;
  "pop" and "indie pop" are distinct, etc. This is a documented design limitation, not a
  bug (see `model_card.md`).
- **`SongRetriever.format_context` is a helper, not part of the live prompt.** The text
  actually sent to Gemini is built by `_format_catalog` in `src/ai_generator.py`.
  `format_context` is currently exercised only by its tests — don't assume editing it
  changes the LLM prompt.
- **Empty/blocked Gemini responses are not yet guarded.** `_call_with_retry` can return
  `None` (e.g. safety block), which currently reaches `_validate_response` and raises
  instead of using the fallback. Guard this if you touch `generate_recommendation`.
- **Tests mock `genai` at construction time**; never make real API calls in tests.
- **`.env`, `PROGRESS.md`, and `about` are git-ignored** (internal tracking). A fresh
  clone won't include them, so keep clone-facing docs (this file, `README.md`,
  `model_card.md`) authoritative.
