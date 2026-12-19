"""Firestore Vector Store RAG retriever (+ offline local markdown fallback).

Uses Vertex AI Embeddings (`text-embedding-005`) + `FirestoreVectorStore` on
the Always-Free `(default)` Firestore database when GCP credentials are active,
and falls back transparently to heading-aware BM25/token overlap search over
local `knowledge/*.md` files when running offline unit tests.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from backend.pit_wall.config import get_config

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_KNOWLEDGE_DIR = _PROJECT_ROOT / "knowledge"
_COLLECTION = "pitwall_knowledge"

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "what", "when", "where", "which", "who", "how", "why", "can", "you", "your",
    "our", "their", "into", "over", "under", "about", "does", "will", "should",
    "have", "has", "had", "but", "not", "all", "any", "one", "two", "more",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in _STOPWORDS]


def _load_local_chunks() -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    if not _KNOWLEDGE_DIR.exists():
        return chunks
    for md_path in sorted(_KNOWLEDGE_DIR.rglob("*.md")):
        if md_path.name.lower() == "readme.md":
            continue
        rel = md_path.relative_to(_KNOWLEDGE_DIR).as_posix()
        text = md_path.read_text(encoding="utf-8").strip()
        title_m = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
        doc_title = title_m.group(1).strip() if title_m else md_path.stem
        for sec in re.split(r"(?m)^(?=##\s+)", text):
            sec = sec.strip()
            if not sec:
                continue
            lines = sec.splitlines()
            if lines[0].strip().startswith("# ") and len(lines) == 1:
                continue
            h2_m = re.match(r"^##\s+(.+)$", lines[0].strip())
            sec_title = h2_m.group(1).strip() if h2_m else "Overview"
            content = f"[{doc_title} — {sec_title}]\n{sec}"
            chunks.append({
                "source": rel,
                "doc_title": doc_title,
                "section": sec_title,
                "content": content,
                "tokens": Counter(_tokenize(content)),
            })
    return chunks


class PitWallRAG:
    """Unified RAG interface over Firestore Vector Store with local fallback."""

    def __init__(self, collection: str = _COLLECTION, prefer_firestore: bool = True) -> None:
        self.collection = collection
        self.prefer_firestore = prefer_firestore
        self._fs_store = None
        self._fs_init_attempted = False
        self._local_chunks: list[dict[str, Any]] | None = None

    def _get_firestore_store(self):
        if not self.prefer_firestore:
            return None
        if self._fs_init_attempted:
            return self._fs_store
        self._fs_init_attempted = True
        cfg = get_config()
        if not cfg.gcp_project_id:
            return None
        try:
            from google.cloud import firestore
            from langchain_google_firestore import FirestoreVectorStore
            from langchain_google_vertexai import VertexAIEmbeddings

            embeddings = VertexAIEmbeddings(
                model_name=cfg.embedding_model,
                project=cfg.gcp_project_id,
                location=cfg.gcp_region,
            )
            client = firestore.Client(project=cfg.gcp_project_id, database=cfg.firestore_database)
            self._fs_store = FirestoreVectorStore(
                collection=self.collection,
                embedding_service=embeddings,
                client=client,
            )
        except Exception as exc:
            print(f"[PITWALL_WARN] FirestoreVectorStore init failed ({type(exc).__name__}: {exc}); using local fallback.")
            self._fs_store = None
        return self._fs_store

    def _search_local(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        if self._local_chunks is None:
            self._local_chunks = _load_local_chunks()
        if not self._local_chunks:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        n_docs = len(self._local_chunks)
        df: Counter[str] = Counter()
        for ch in self._local_chunks:
            for t in ch["tokens"]:
                df[t] += 1

        scored = []
        for ch in self._local_chunks:
            score = 0.0
            for t in q_tokens:
                tf = ch["tokens"].get(t, 0)
                if tf > 0:
                    idf = math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
                    score += idf * (1.0 + math.log(tf))
            if score > 0:
                scored.append((score, ch))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "source": ch["source"],
                "section": ch["section"],
                "content": ch["content"],
                "score": round(sc, 4),
                "backend": "local_markdown_fallback",
            }
            for sc, ch in scored[:k]
        ]

    def search(self, query: str, k: int = 3) -> dict[str, Any]:
        t0 = time.perf_counter()
        store = self._get_firestore_store()
        if store is not None:
            try:
                try:
                    docs_and_scores = store.similarity_search_with_score(query, k=k)
                    rows = [
                        {
                            "source": d.metadata.get("source", ""),
                            "section": d.metadata.get("section", ""),
                            "content": d.page_content,
                            "score": round(float(sc), 4),
                            "backend": "firestore_vector",
                        }
                        for d, sc in docs_and_scores
                    ]
                except NotImplementedError:
                    docs = store.similarity_search(query, k=k)
                    rows = [
                        {
                            "source": d.metadata.get("source", ""),
                            "section": d.metadata.get("section", ""),
                            "content": d.page_content,
                            "score": 1.0,
                            "backend": "firestore_vector",
                        }
                        for d in docs
                    ]
                if rows:
                    return {
                        "query": query,
                        "backend": "firestore_vector",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "results": rows,
                    }
            except Exception as exc:
                print(f"[PITWALL_WARN] FirestoreVectorStore query failed ({type(exc).__name__}: {exc}); using local fallback.")

        hits = self._search_local(query, k=k)
        return {
            "query": query,
            "backend": "local_markdown_fallback",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "results": hits,
        }

    def index_debrief(self, session_id: str, driver: int, summary: str, metadata: dict[str, Any] | None = None) -> bool:
        """Persist a post-race debrief back into Firestore Vector Store for future recall."""
        store = self._get_firestore_store()
        if store is None:
            return False
        try:
            from langchain_core.documents import Document

            doc_id = f"debrief_{re.sub(r'[^a-zA-Z0-9_-]', '_', session_id)}_{driver}"
            meta = {"source": f"debriefs/{session_id}", "section": f"Driver {driver}", "kind": "debrief", **(metadata or {})}
            store.add_documents([Document(page_content=summary, metadata=meta)], ids=[doc_id])
            return True
        except Exception:
            return False


rag_store = PitWallRAG()
