# AI Music Recommender — RAG-Powered Upgrade

**Course:** AI110 | Foundations of AI Engineering — CodePath, Spring 2026

---

## Project Summary

This project extends the **Music Recommender Simulation** originally built in Modules 1–3 of AI110. The original version used a rule-based weighted scoring engine to match songs against user profiles. This upgraded version adds a full **Retrieval-Augmented Generation (RAG)** pipeline: natural-language queries are parsed into structured preferences, the best-matching songs are retrieved from a 18-song catalog, and Google Gemini 2.0 Flash generates a personalized explanation of why each recommendation fits.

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
| AI Generator | `src/ai_generator.py` | Calls Gemini 2.0 Flash; retries on rate limits; validates response |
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

### Why Gemini 2.0 Flash (free tier)?

This is a course project. Gemini 2.0 Flash via Google AI Studio has no cost barrier for students — no billing setup, no credit card. The quality is more than sufficient for a 5-song recommendation task with a short context window. The architecture is model-agnostic: swapping in a different LLM requires only changing `src/ai_generator.py`.

### Keyword matching vs. embeddings for retrieval

The retriever uses keyword matching (parsing genre, mood, energy, decade, tags from the query) rather than semantic embeddings. This was a deliberate choice for explainability and simplicity — the scoring logic is the same weighted formula from the original project, so the RAG layer builds directly on prior work rather than replacing it. The trade-off is brittle parsing: a query phrased unusually may not extract the right preferences. Embedding-based retrieval would generalize better but would add a vector store dependency and obscure the scoring logic.

### 18-song catalog limitation

The catalog is intentionally small — it was built for the original classroom simulation. This means some queries return thin results (e.g., a rock fan gets at most one genre-matched song). The architecture would scale to a larger catalog without code changes; the CSV is the only data source.

---

## Testing Summary

> This section will be completed in Step 4 (Reliability and Evaluation).

Planned coverage:
- Unit tests for query parsing (does `_parse_query` extract genre/mood/energy correctly?)
- Unit tests for song scoring (does `score_song` return expected values for known inputs?)
- Integration test for the full pipeline (does `recommend()` return a well-formed result dict?)
- Guardrail test (does `_validate_response` correctly flag a hallucinated title?)
- Fallback test (does the system return a ranked list when the API key is missing?)

---

## Reflection

> This section will be completed in Step 5 (Reflection and Ethics).

Topics to cover:
- What worked well and what didn't in the RAG integration
- Bias inherited from the original weighted scoring (genre dominance, binary matching)
- What a production version of this system would need (larger catalog, embeddings, user feedback loop)
- Ethical considerations: filter bubbles, transparency of AI-generated recommendations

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
│   └── app.py                 # Streamlit web UI
├── tests/
│   └── test_recommender.py    # Unit tests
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
| AI Model | Google Gemini 2.0 Flash (`google-generativeai`) |
| Web UI | Streamlit |
| Data | pandas, CSV |
| Formatting | tabulate |
| Testing | pytest |
| Config | python-dotenv |

---

## Related Documents

- [Model Card](model_card.md) — bias analysis, limitations, and intended use
