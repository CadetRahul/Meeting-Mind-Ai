import logging
import math
import os
import re

import httpx

from services.transcript_utils import has_speakers

logger = logging.getLogger("meetingmind.rag")

CHUNK_CHARS = 500
EMBED_BATCH = 32
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "for", "with",
    "is", "are", "was", "were", "be", "been", "it", "this", "that", "these", "those", "as",
    "by", "from", "about", "what", "who", "when", "where", "why", "how", "did", "do", "does",
    "we", "you", "i", "they", "he", "she", "them", "our", "your", "their", "so", "then", "there",
}


class RAGAgent:
    """Retrieval for one meeting.

    build_index(): cuts the transcript into timestamped chunks and (if the embedding
    model is available in Ollama) turns each into a vector.
    retrieve(): finds the chunks most relevant to a question.

    Search modes
      semantic - embeddings via Ollama (`ollama pull nomic-embed-text`) - understands meaning
      keyword  - BM25 word matching, works with nothing extra installed
    If embeddings aren't available it automatically falls back to keyword mode.
    """

    def __init__(self):
        self.ollama_url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
        self.embed_model = os.getenv("EMBED_MODEL", "nomic-embed-text")

    # ---- indexing ------------------------------------------------------

    def build_index(self, segments: list[dict]) -> dict:
        chunks = self._chunk(segments)
        embeddings = None
        if chunks:
            try:
                embeddings = self._embed([c["text"] for c in chunks], kind="document")
            except Exception as exc:
                logger.warning(
                    "Embeddings unavailable (%s) - using keyword search. "
                    "For smarter search run: ollama pull %s", exc, self.embed_model,
                )
        return {
            "mode": "semantic" if embeddings else "keyword",
            "embed_model": self.embed_model if embeddings else None,
            "chunks": chunks,
            "embeddings": embeddings,
        }

    def _chunk(self, segments: list[dict]) -> list[dict]:
        labeled = has_speakers(segments)
        chunks, current = [], []

        def flush():
            if not current:
                return
            speakers = []
            for s in current:
                if s.get("speaker") and s["speaker"] not in speakers:
                    speakers.append(s["speaker"])
            chunks.append({
                "id": len(chunks),
                "start": current[0]["start"],
                "end": current[-1]["end"],
                "speaker": ", ".join(speakers) if labeled else None,
                "text": " ".join(
                    f"{s['speaker']}: {s['text']}" if labeled and s.get("speaker") else s["text"]
                    for s in current
                ),
            })

        for seg in segments:
            size = sum(len(s["text"]) for s in current)
            if current and size + len(seg["text"]) > CHUNK_CHARS:
                flush()
                current[:] = current[-1:]  # keep 1 segment of overlap for context
            current.append(seg)
        flush()
        return chunks

    # ---- retrieval -----------------------------------------------------

    def retrieve(self, index: dict, query: str, k: int = 5) -> list[dict]:
        chunks = index.get("chunks", [])
        if not chunks:
            return []

        scores = None
        if index.get("embeddings"):
            try:
                q_vec = self._embed([query], kind="query")[0]
                scores = [self._cosine(q_vec, vec) for vec in index["embeddings"]]
            except Exception as exc:
                logger.warning("Query embedding failed (%s) - falling back to keyword search", exc)
        if scores is None:
            scores = self._bm25(query, [c["text"] for c in chunks])

        ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:k]
        hits = [{**chunks[i], "score": round(scores[i], 4)} for i in ranked if scores[i] > 0]
        return sorted(hits, key=lambda h: h["start"])  # read them in meeting order

    # ---- embeddings ----------------------------------------------------

    def _embed(self, texts: list[str], kind: str) -> list[list[float]]:
        # nomic-embed-text works best with these task prefixes
        prefix = ""
        if "nomic" in self.embed_model:
            prefix = "search_query: " if kind == "query" else "search_document: "
        vectors: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH):
            batch = [prefix + t for t in texts[i:i + EMBED_BATCH]]
            r = httpx.post(
                f"{self.ollama_url}/api/embed",
                json={"model": self.embed_model, "input": batch},
                timeout=120,
            )
            r.raise_for_status()
            vectors.extend(r.json()["embeddings"])
        if len(vectors) != len(texts):
            raise RuntimeError("Embedding count mismatch")
        return vectors

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na and nb else 0.0

    # ---- keyword fallback (BM25) -------------------------------------------

    @staticmethod
    def _tokens(text: str) -> list[str]:
        words = re.findall(r"\w+", text.lower())
        kept = [w for w in words if w not in STOPWORDS]
        return kept or words

    def _bm25(self, query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        doc_tokens = [self._tokens(d) for d in docs]
        n = len(docs)
        avg_len = sum(len(t) for t in doc_tokens) / n or 1.0
        q_terms = set(self._tokens(query))

        df = {t: sum(1 for toks in doc_tokens if t in toks) for t in q_terms}
        scores = []
        for toks in doc_tokens:
            score = 0.0
            for term in q_terms:
                tf = toks.count(term)
                if not tf:
                    continue
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(toks) / avg_len))
            scores.append(score)
        return scores
