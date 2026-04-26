import logging
import time
from pathlib import Path

from src.rag_engine import SongRetriever
from src.ai_generator import MusicAIAdvisor
from src.model_config import MODEL_NAME, MODEL_PROVIDER

logger = logging.getLogger(__name__)

_DEFAULT_CSV = Path(__file__).parent.parent / "data" / "songs.csv"


class MusicRAGPipeline:
    """End-to-end RAG pipeline: retrieve relevant songs, then generate a
    model-grounded natural-language recommendation."""

    def __init__(self, csv_path: str | Path = _DEFAULT_CSV) -> None:
        logger.info("[Pipeline] Initializing retriever and advisor...")
        self._retriever = SongRetriever(csv_path)
        self._advisor = MusicAIAdvisor()
        logger.info("[Pipeline] Ready")

    def recommend(self, user_query: str, top_k: int = 5) -> dict:
        """Run the full RAG pipeline for a free-text query.

        Returns a dict with:
          query               — the original query
          retrieved_songs     — list of top_k song dicts from the retriever
          ai_recommendation   — model-generated natural-language response
          metadata            — timing, counts, and model info
        """
        logger.info("[Pipeline] Query: %r", user_query)

        # ── Step 1: Retrieve ───────────────────────────────────────────────────
        t0 = time.time()
        retrieved = self._retriever.retrieve_relevant_songs(user_query, top_k=top_k)
        retrieval_ms = (time.time() - t0) * 1000
        logger.info(
            "[Retrieval] %.1fms — %d songs retrieved", retrieval_ms, len(retrieved)
        )

        # ── Step 2: Generate ───────────────────────────────────────────────────
        t1 = time.time()
        ai_recommendation = self._advisor.generate_recommendation(
            user_query, retrieved
        )
        generation_ms = (time.time() - t1) * 1000
        logger.info("[Generation] %.1fms", generation_ms)

        return {
            "query": user_query,
            "retrieved_songs": retrieved,
            "ai_recommendation": ai_recommendation,
            "metadata": {
                "retrieval_time_ms": round(retrieval_ms, 1),
                "generation_time_ms": round(generation_ms, 1),
                "songs_retrieved_count": len(retrieved),
                "model_used": MODEL_NAME,
                "model_provider": MODEL_PROVIDER,
            },
        }
