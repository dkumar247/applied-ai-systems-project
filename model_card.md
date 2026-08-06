# Model Card: VibeFinder 2.0

**Version:** 2.0 — RAG-Augmented Music Recommender
**Updated:** April 2026

---

## 1. Model Details

**Name:** VibeFinder 2.0

**What it is:** A Retrieval-Augmented Generation (RAG) music recommendation system. It combines a rule-based weighted scoring engine (VibeFinder 1.0, built in Modules 1–3) with Google Gemini 2.5 Flash to produce natural-language recommendations grounded in a fixed song catalog.

**AI model used:** Google Gemini 2.5 Flash, accessed via the `google-genai` Python SDK. Gemini is used exclusively for the generation step — it does not perform retrieval and cannot add songs to the results that were not already scored by the retrieval layer.

**How it works (brief):**
1. The user submits a free-text query describing their mood, activity, or musical preferences.
2. A keyword-based query parser extracts structured preferences (genre, mood, energy level, decade, mood tags).
3. All 18 catalog songs are scored using the same weighted formula from VibeFinder 1.0. The top 5 are retrieved.
4. The 5 retrieved songs are formatted as context and sent to Gemini with a system prompt restricting recommendations to the provided catalog only.
5. Gemini generates a personalized natural-language explanation. A post-generation validation step checks that all quoted song titles exist in the retrieved set.

**What it is not:** A trained model. VibeFinder 2.0 does not learn from user feedback, listening history, or any form of training data. Gemini 2.5 Flash is a pre-trained model hosted by Google; this project calls it via API and does not fine-tune it.

---

## 2. Intended Use

**Primary audience:** Students, hobbyists, and educators interested in understanding how RAG pipelines work in practice.

**Intended uses:**
- Exploring how retrieval-augmented generation works end-to-end
- Demonstrating how a rule-based system can be extended with an LLM generation layer
- Classroom use in AI/ML courses (specifically CodePath AI110)
- Portfolio demonstration of RAG system design

**Not intended for:**
- Deployment in any real music streaming application
- Making high-stakes recommendations or decisions about user taste at scale
- Users who need broad music discovery beyond 18 songs
- Any context requiring production-level reliability, latency, or catalog coverage

---

## 3. Knowledge Source (Data)

VibeFinder 2.0 is **retrieval-based, not trained**. It has no model weights of its own. All recommendations are grounded in `data/songs.csv`, with supplemental narrative retrieval hints stored in `data/song_notes.csv`.

**Catalog:** 18 songs, 13 attributes per song.

| Attribute | Type | Description |
| --- | --- | --- |
| `title` | string | Song title |
| `artist` | string | Artist name |
| `genre` | string | Musical genre (e.g., pop, lofi, rock, jazz) |
| `mood` | string | Emotional tone (e.g., happy, chill, intense, moody) |
| `energy` | float (0–1) | Perceived intensity and activity level |
| `tempo_bpm` | float | Beats per minute |
| `valence` | float (0–1) | Musical positiveness; higher = more upbeat |
| `danceability` | float (0–1) | Suitability for dancing |
| `acousticness` | float (0–1) | Confidence the track is acoustic |
| `popularity` | int (0–100) | Estimated mainstream popularity |
| `release_decade` | int | Decade of release (e.g., 1990, 2010) |
| `mood_tags` | string | Pipe-separated detailed descriptors (e.g., `euphoric\|upbeat\|summery`) |

**Genres represented:** pop, lofi, rock, ambient, jazz, synthwave, indie pop, r&b, electronic, country, metal, hip-hop, blues.

**Moods represented:** happy, chill, intense, relaxed, focused, moody, sad, energetic, nostalgic, angry, romantic, uplifting, melancholic, groovy.

**Important caveats:**
- The songs are fictional and their attributes were manually assigned, not measured from real audio.
- The catalog was created for a classroom simulation, not as a representative sample of any musical tradition.
- The supplemental notes file is also hand-written, so its coverage and phrasing reflect author choices rather than objective musical analysis.
- Gemini 2.5 Flash has its own training data (a large pre-trained LLM) but is constrained by the system prompt to only discuss songs present in the retrieved catalog. Its broader world knowledge is intentionally suppressed.

---

## 4. Limitations and Bias

### Catalog coverage imbalance

The catalog contains 3 lofi songs but only 1 rock song. A lofi listener receives 3 genre-matched results; a rock listener receives 1. This is not a reflection of music quality — it is a consequence of how the original 18-song dataset was constructed. Any genre underrepresented in the catalog will produce thinner, less personalized results.

### Binary keyword matching

The query parser matches genres and moods as exact strings. "Indie pop" and "pop" are treated as completely unrelated preferences. A user who types "pop music" receives zero credit toward a song labeled "indie pop," even though the genres heavily overlap sonically. Similarly, "chill" and "relaxed" are treated as different moods with no partial credit. This brittleness is a fundamental limitation of keyword-based retrieval versus embedding-based retrieval.

### Small catalog

18 songs cannot serve the full range of human musical taste. After retrieval, Gemini is constrained to discuss only those 5 retrieved songs — it cannot surface anything outside the catalog regardless of how clearly the user expresses a preference. Users with niche tastes (e.g., blues, metal) will see the same 1–2 songs repeatedly.

### Unused numerical features

`valence`, `danceability`, `acousticness`, and `tempo_bpm` are stored in every row of `songs.csv` but are not used in the base retrieval scoring formula. Two songs with identical genre, mood, and energy values will receive identical scores even if one is bright and danceable and the other is slow and acoustic. This means the retrieval layer is less precise than the available data would allow.

### Hand-authored note bias

The RAG enhancement adds a second retrieval source, `song_notes.csv`, with natural-language descriptions like "late-night debugging" or "front-porch sunsets." This improves coverage for vague queries, but it introduces a new kind of bias: whichever scenarios are described explicitly become easier to retrieve. Songs with richer or more evocative note text may gain an advantage over songs whose notes are shorter or less specific.

### AI hallucination risk

Gemini 2.5 Flash is a general-purpose LLM that has been trained on a large corpus of music knowledge. Without guardrails, it could reference real songs outside the catalog, invent song titles, or confuse artist names. This risk is mitigated (see Section 5) but not fully eliminated: the validation step only checks quoted strings, so a hallucinated title that appears unquoted in the response would pass without a warning.

### Genre dominance in scoring

Inherited from VibeFinder 1.0: a genre match awards +2.0 points while a mood match awards only +1.0. A song that matches the user's genre but has the wrong mood and poor energy alignment can still outrank a song from a different genre that is a near-perfect emotional fit. This creates a genre bubble — the top 5 will almost always be dominated by the user's stated genre regardless of catalog diversity.

---

## 5. Guardrails and Safety

| Guardrail | Where | What it does |
| --- | --- | --- |
| System prompt constraint | `src/ai_generator.py` | Instructs Gemini: "ONLY recommend songs from the provided catalog. Do not invent or suggest songs not in the list." |
| Post-generation validation | `src/ai_generator.py` | Scans all quoted strings in the response; flags any title not found in the retrieved catalog with an inline `[Validation warning: ...]` message |
| Graceful fallback | `src/ai_generator.py` | If the Gemini API call fails for any reason, returns a plain numbered ranked list — the system never crashes or returns an empty response |
| Rate limit retry | `src/ai_generator.py` | On `ResourceExhausted` (HTTP 429), retries up to 3 times with exponential backoff (2s, 4s, 8s) before triggering the fallback |
| Deferred API import | `src/main.py` | `--classic` mode never imports `MusicAIAdvisor`, so no API key is required for rule-based-only use |

**Residual risk:** The validation step only flags quoted titles. Gemini could reference a non-catalog song without quoting its title and the check would miss it. A more robust approach would use named entity extraction or stricter output format enforcement.

---

## 6. Evaluation Results

### Test suite — 35 tests, 0 failures

Four pytest test files exercise the full system without a Gemini API key:

| Test file | Tests | What is verified |
| --- | --- | --- |
| `tests/test_rag_engine.py` | 15 | Retrieval results, ranking order (genre-matched songs score first), genre/mood relevance, edge cases (empty query, gibberish, `top_k` > catalog size), second-source retrieval improvement cases, `format_context` output |
| `tests/test_ai_generator.py` | 10 | EnvironmentError on missing API key, guardrail validation (passes for real titles, flags hallucinated titles, case-insensitive), fallback response with full and empty catalog, and fallback on empty/blocked model responses |
| `tests/test_rag_pipeline.py` | 8 | Pipeline initialization, all 4 documented output keys, query preservation, `top_k` parameter, timing metadata fields, mocked AI output passes through correctly |
| `tests/test_recommender.py` | 2 | Original rule-based scorer (Modules 1–3, unchanged) |

Run: `pytest` (no API key required)

### Evaluation harness — reliability 8/8, enhancement 4/4

`src/evaluation.py` tests the retrieval layer against 8 diverse reliability queries and a second set of 4 enhancement-focused comparison queries. The reliability suite evaluates each query on four criteria: got results, genre relevance (expected genre in top-3), mood relevance (expected mood in top-3), and consistency (same results on repeat run).

**Result: 8/8 test cases passed, 32/32 individual checks passed.**

| Query | Top-3 genres | Top-3 moods |
| --- | --- | --- |
| "chill lofi music for studying" | lofi, lofi, lofi | chill, chill, focused |
| "high energy rock music for working out" | rock, pop, electronic | intense, happy, energetic |
| "nostalgic country music from the 2000s" | country, country, jazz | nostalgic, uplifting, relaxed |
| "happy pop music for a summer party" | pop, pop, indie pop | happy, intense, happy |
| "romantic r&b slow and warm music" | r&b, r&b, country | romantic, sad, uplifting |
| "energetic electronic club music" | electronic, pop, pop | energetic, intense, happy |
| "ambient chill music for meditation" | ambient, lofi, lofi | chill, chill, chill |
| "blues groovy soulful laid-back music" | blues, r&b, r&b | groovy, sad, romantic |

**Key observations:**
- Genre-matched songs reliably appear in position 1 for all queries, confirming the +2.0 genre weight dominates scoring.
- The catalog's single rock song ("Storm Runner") consistently appears as the top result for any rock/intense query.
- Lofi queries saturate all three top-3 slots because the catalog has 3 lofi songs — a direct illustration of catalog imbalance.
- For ambient and blues queries, the lone catalog song of that genre appears in position 1, with lofi/r&b songs filling the remaining slots by energy proximity.
- Results are perfectly deterministic: every query returns identical results on repeat runs (no randomness in the retrieval formula).

Run the harness: `python -m src.evaluation`

### RAG enhancement result

The upgraded retriever uses a second source, `song_notes.csv`, to support scenario-based matching that the original keyword parser handled poorly. On 4 note-driven comparison queries, the baseline retriever using only structured metadata recovered the expected song in the top-3 just 1 time. The enhanced retriever recovered the expected song in the top-3 all 4 times.

This is a measurable improvement for prompts like:
- "need something for late-night debugging at my desk"
- "play something for neon-lit highway cruising after midnight"
- "give me a front porch sunset and dusty roads kind of song"

The enhancement does not turn the project into full semantic search, but it does demonstrate a defensible RAG improvement beyond the original single-source retrieval setup.

---

## 7. AI Collaboration Disclosure

This project was built with AI coding assistance throughout the implementation process. The user used prompt-driven help to scaffold the repo, document progress in `PROGRESS.md`, generate tests, and draft submission-facing documentation. AI assistance was used for code generation, refactoring, architecture diagram drafting, and documentation cleanup, but the final project still required human review to reconcile inconsistencies and verify behavior.

**AI collaboration was valuable for:**

One helpful AI suggestion was to separate the system into retrieval, generation, and orchestration modules instead of bolting LLM calls directly into the original recommender. That structure made the project easier to test because `rag_engine.py`, `ai_generator.py`, and `rag_pipeline.py` could each be validated independently. It also made the classic rule-based mode easier to preserve, which was useful for comparing the original and upgraded versions of the project.

**AI collaboration produced a flawed or incorrect suggestion:**

One flawed outcome of the AI-assisted workflow was inconsistency across the repo when the project direction changed from a Claude-oriented setup to a Gemini-based implementation. Some generated documentation and progress notes kept older provider and model names after the code had moved on. Fixing that required human review to reconcile the docs with the real implementation, update stale labels, and make sure the final submission told one technically accurate story.

**Takeaway:** AI assistance accelerated implementation significantly but required active review. Every generated code block was read, tested, and sometimes corrected before use. The AI functioned as a fast first-draft author, not an autonomous decision-maker — the design decisions, architectural choices, and bug investigations were human-led.

---

## 8. Strengths

**From VibeFinder 1.0 (preserved):**
- Fully transparent scoring: every recommendation comes with an explicit score and the reasons behind it
- No black-box behavior in the retrieval layer — the math is readable in `src/recommender.py`
- Fast: scoring all 18 songs takes milliseconds with no external dependencies (in `--classic` mode)

**Added in VibeFinder 2.0:**
- Natural-language output: Gemini turns a ranked list into a coherent, personalized explanation
- Web UI: Streamlit app with expandable retrieval details makes the RAG process visible to non-technical users
- Observability: Python `logging` records query parsing results, retrieval scores, prompt length, response time, and validation outcomes at every pipeline step
- Resilience: the system degrades gracefully — API failures produce a usable ranked list, not a crash

---

## 9. Future Work

**1. Embedding-based retrieval.** Replace keyword parsing with a sentence embedding model (e.g., `sentence-transformers`). A vector similarity search would correctly match "I want something calming" with songs tagged "relaxed" and "chill" even if neither word appears in the query.

**2. Score the unused numerical features.** Add proximity scoring for `valence`, `danceability`, and `acousticness` in the retrieval formula. A user asking for "something upbeat and danceable" should surface high-valence, high-danceability songs even if the genre or mood label isn't an exact match.

**3. Expand the catalog.** 18 songs is not a real recommendation system. Even 200 songs with balanced genre and mood coverage would dramatically improve result quality and reduce the genre-bubble problem.

**4. Structured output enforcement.** Instead of post-hoc regex validation, use Gemini's structured output mode to constrain the response to a JSON schema that only permits song titles from the retrieved list. This would close the residual hallucination risk identified in Section 5.

**5. User feedback loop.** Add a thumbs-up / thumbs-down UI in Streamlit and log the feedback. Even without retraining the retrieval formula, the logged data would provide a real evaluation signal for measuring recommendation quality over time.

---

## 10. Personal Reflection

The biggest lesson from this project is that adding an LLM does not remove the limits of the system underneath it. VibeFinder 2.0 feels much more polished than the original rule-based recommender because the interface accepts natural language and the response sounds thoughtful, but the core ranking logic is still driven by a small hand-built catalog and simple weighted rules. That made the project a good reminder that better language does not automatically mean better reasoning or better data.

The evaluation step made the genre-dominance bias impossible to ignore. In the original recommender, the higher genre weight was just a design choice. In the RAG version, that same bias becomes easier to miss because Gemini can write a smooth explanation that makes the top result sound intentional and personalized. In other words, the LLM layer can mask weaknesses in the retrieval layer unless the project exposes its intermediate steps and measures them directly.

This project also clarified a trade-off between transparency and user experience. The rule-based system is simple to inspect and explain, but it feels rigid. The RAG version is more natural and engaging, but some of that fluency comes from a model whose internal reasoning is not visible in the same way. The most responsible version of this project is not the one with the fanciest output. It is the one that stays honest about where the recommendation came from, what the catalog leaves out, and what the guardrails still fail to catch.

If I extended this further, I would focus less on making the writing sound better and more on improving the retrieval foundation. A larger balanced catalog, softer semantic matching, and explicit user feedback would improve recommendation quality more than adding extra prompt engineering alone. That is probably the most important engineering takeaway from the project: strong AI systems depend as much on careful data design and evaluation as they do on the model itself.
