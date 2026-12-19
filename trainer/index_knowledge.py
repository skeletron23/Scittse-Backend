"""Index `knowledge/**/*.md` into Cloud Firestore Vector Store (Phase 3 RAG).

Splits markdown files cleanly on `## ` headings so each engineering rule,
compound trait, radio guideline, or circuit corner guide stays intact inside a
single compact chunk (~20-35 chunks total -> only ~1-2 Firestore read ops per
kNN vector query!).

Uses deterministic document IDs so re-running updates chunks in place with zero
duplicates.

Usage:
    python -m trainer.index_knowledge
    python -m trainer.index_knowledge --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
COLLECTION_NAME = "pitwall_knowledge"


def load_and_chunk_knowledge(knowledge_dir: Path = KNOWLEDGE_DIR, max_chars: int = 1200) -> list[dict[str, Any]]:
    """Split markdown files into heading-aware, self-contained RAG chunks."""
    chunks: list[dict[str, Any]] = []
    if not knowledge_dir.exists():
        return chunks

    for md_path in sorted(knowledge_dir.rglob("*.md")):
        if md_path.name.lower() == "readme.md":
            continue
        rel_source = md_path.relative_to(knowledge_dir).as_posix()
        text = md_path.read_text(encoding="utf-8").strip()
        if not text:
            continue

        # Extract top-level document title for context prefix
        title_match = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
        doc_title = title_match.group(1).strip() if title_match else md_path.stem

        # Split by H2 headings
        sections = re.split(r"(?m)^(?=##\s+)", text)
        for sec in sections:
            sec = sec.strip()
            if not sec or sec.startswith("# "):
                # Skip lone H1 header block if no body
                lines = [ln.strip() for ln in sec.splitlines() if ln.strip() and not ln.strip().startswith("# ")]
                if not lines:
                    continue
            h2_match = re.match(r"^##\s+(.+)$", sec.splitlines()[0].strip())
            sec_title = h2_match.group(1).strip() if h2_match else "Overview"

            # Sub-split only if a section exceeds max_chars
            if len(sec) <= max_chars:
                parts = [sec]
            else:
                paras = sec.split("\n\n")
                parts = []
                buf = ""
                for p in paras:
                    if buf and len(buf) + len(p) + 2 > max_chars:
                        parts.append(buf.strip())
                        buf = p
                    else:
                        buf = f"{buf}\n\n{p}".strip() if buf else p
                if buf.strip():
                    parts.append(buf.strip())

            for idx, body in enumerate(parts):
                enriched = f"[{doc_title} — {sec_title}]\n{body}"
                chunk_id = hashlib.sha1(f"{rel_source}::{sec_title}::{idx}".encode("utf-8")).hexdigest()[:16]
                chunks.append({
                    "id": chunk_id,
                    "content": enriched,
                    "metadata": {
                        "source": rel_source,
                        "doc_title": doc_title,
                        "section": sec_title,
                        "chunk_index": idx,
                        "kind": "handbook",
                    },
                })
    return chunks


def index_to_firestore(
    chunks: list[dict[str, Any]],
    project_id: str,
    region: str,
    database: str,
    embedding_model: str,
    collection: str = COLLECTION_NAME,
) -> int:
    from google.cloud import firestore
    from langchain_core.documents import Document
    from langchain_google_firestore import FirestoreVectorStore
    from langchain_google_vertexai import VertexAIEmbeddings

    embeddings = VertexAIEmbeddings(
        model_name=embedding_model,
        project=project_id,
        location=region,
    )
    client = firestore.Client(project=project_id, database=database)
    store = FirestoreVectorStore(
        collection=collection,
        embedding_service=embeddings,
        client=client,
    )
    docs = [Document(page_content=c["content"], metadata=c["metadata"]) for c in chunks]
    ids = [c["id"] for c in chunks]
    store.add_documents(docs, ids=ids)
    return len(docs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chunk & index knowledge/*.md into Firestore Vector Store.")
    parser.add_argument("--project", type=str, default=os.getenv("GCP_PROJECT_ID", "scittse-backend"))
    parser.add_argument("--region", type=str, default=os.getenv("GCP_REGION", "us-central1"))
    parser.add_argument("--database", type=str, default=os.getenv("FIRESTORE_DATABASE", "(default)"))
    parser.add_argument("--embedding-model", type=str, default=os.getenv("PITWALL_EMBEDDING_MODEL", "text-embedding-005"))
    parser.add_argument("--collection", type=str, default=COLLECTION_NAME)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    chunks = load_and_chunk_knowledge()
    print(f"[RAG] Prepared {len(chunks)} chunk(s) from {KNOWLEDGE_DIR}")
    for c in chunks[:5]:
        print(f"  - {c['id']} | {c['metadata']['source']} :: {c['metadata']['section']} ({len(c['content'])} chars)")

    if args.dry_run:
        return 0

    n = index_to_firestore(
        chunks=chunks,
        project_id=args.project,
        region=args.region,
        database=args.database,
        embedding_model=args.embedding_model,
        collection=args.collection,
    )
    print(f"[RAG] Indexed {n} chunk(s) into Firestore collection '{args.collection}' (db={args.database})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
