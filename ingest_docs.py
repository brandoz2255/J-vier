#!/usr/bin/env python3
"""
Ingest markdown docs into Postgres + pgvector.

Usage:
  python tools/ingest_docs.py --dsn "$PG_DSN" --docs_dir docs --model sentence-transformers/all-MiniLM-L6-v2

Notes:
- Auto-detects embedding dimension from the model and creates vector(dim).
- Parses optional YAML-ish frontmatter between --- lines (simple parser, no extra deps).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import psycopg
from psycopg.rows import dict_row
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


@dataclass
class DocMeta:
    doc_path: str
    doc_type: str
    title: str
    status: Optional[str] = None
    component: Optional[str] = None


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def detect_doc_type(path: Path) -> str:
    parts = set(path.parts)
    if "adrs" in parts:
        return "adr"
    if "spec" in parts:
        return "spec"
    if "decisions" in parts:
        return "ledger"
    if "research" in parts:
        return "research"
    if "reviews" in parts:
        return "review"
    return "doc"


def parse_frontmatter(md: str) -> Tuple[Dict[str, str], str]:
    """
    Minimal frontmatter parser:
    ---
    key: value
    key2: value2
    ---
    body...

    Returns (metadata_dict, body).
    If no frontmatter, returns ({}, md).
    """
    md = md.lstrip()
    if not md.startswith("---"):
        return {}, md

    lines = md.splitlines()
    if len(lines) < 3:
        return {}, md

    # find closing ---
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}, md

    meta_lines = lines[1:end_idx]
    body_lines = lines[end_idx + 1 :]

    meta: Dict[str, str] = {}
    for line in meta_lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # very simple key: value
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, "\n".join(body_lines).lstrip()


def infer_title(path: Path, metadata: Dict[str, str], body: str) -> str:
    if "title" in metadata and metadata["title"].strip():
        return metadata["title"].strip()
    m = re.search(r"^#\s+(.+)$", body, flags=re.MULTILINE)
    if m:
        return m.group(1).strip()
    return path.stem


def chunk_markdown_by_headings(md: str, max_chars: int = 1800, overlap: int = 200) -> List[str]:
    md = md.strip()
    if not md:
        return []

    matches = list(HEADING_RE.finditer(md))
    if not matches:
        return _chunk_by_size(md, max_chars=max_chars, overlap=overlap)

    blocks: List[str] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        blocks.append(md[start:end].strip())

    chunks: List[str] = []
    for b in blocks:
        if len(b) <= max_chars:
            chunks.append(b)
        else:
            chunks.extend(_chunk_by_size(b, max_chars=max_chars, overlap=overlap))
    return chunks


def _chunk_by_size(text: str, max_chars: int, overlap: int) -> List[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    step = max_chars - overlap
    i = 0
    while i < len(text):
        chunk = text[i : i + max_chars].strip()
        if chunk:
            chunks.append(chunk)
        i += step
    return chunks


def pgvector_literal(vec: List[float]) -> str:
    # pgvector accepts: '[1,2,3]'
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


def connect(dsn: str):
    return psycopg.connect(dsn, row_factory=dict_row)


def ensure_schema(conn, dim: int):
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    # Create table (vector dim embedded in SQL)
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS rag_chunks (
          id            bigserial PRIMARY KEY,
          doc_path      text NOT NULL,
          doc_type      text NOT NULL,
          title         text,
          status        text,
          component     text,
          chunk_index   int NOT NULL,
          content       text NOT NULL,
          content_hash  text NOT NULL,
          embedding     vector({dim}),
          created_at    timestamptz NOT NULL DEFAULT now(),
          updated_at    timestamptz NOT NULL DEFAULT now(),
          UNIQUE (doc_path, chunk_index)
        );
        """
    )

    conn.execute("CREATE INDEX IF NOT EXISTS rag_chunks_doc_path_idx ON rag_chunks (doc_path);")
    conn.execute("CREATE INDEX IF NOT EXISTS rag_chunks_type_status_idx ON rag_chunks (doc_type, status);")

    # Note: ivfflat index requires ANALYZE and works best after bulk load.
    conn.execute(
        """
        DO $$
        BEGIN
          IF NOT EXISTS (
            SELECT 1 FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE c.relname = 'rag_chunks_embedding_idx'
          ) THEN
            -- Create ivfflat for cosine distance
            EXECUTE 'CREATE INDEX rag_chunks_embedding_idx ON rag_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);';
          END IF;
        END $$;
        """
    )

    conn.commit()


def upsert_chunk(
    conn,
    meta: DocMeta,
    chunk_index: int,
    content: str,
    content_hash: str,
    embedding: List[float],
) -> str:
    vec_lit = pgvector_literal(embedding)
    # Upsert by (doc_path, chunk_index)
    res = conn.execute(
        """
        INSERT INTO rag_chunks (doc_path, doc_type, title, status, component, chunk_index, content, content_hash, embedding)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)
        ON CONFLICT (doc_path, chunk_index) DO UPDATE
        SET doc_type=EXCLUDED.doc_type,
            title=EXCLUDED.title,
            status=EXCLUDED.status,
            component=EXCLUDED.component,
            content=EXCLUDED.content,
            content_hash=EXCLUDED.content_hash,
            embedding=EXCLUDED.embedding,
            updated_at=now()
        RETURNING (xmax = 0) AS inserted;
        """,
        (
            meta.doc_path,
            meta.doc_type,
            meta.title,
            meta.status,
            meta.component,
            chunk_index,
            content,
            content_hash,
            vec_lit,
        ),
    ).fetchone()

    # If the row existed and content_hash is unchanged, we still updated unless we check first.
    # We can do a pre-check for hash to avoid needless writes:
    # Keeping it simple here; still correct and fast enough for docs-scale ingestion.
    return "inserted" if res and res["inserted"] else "updated"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default=os.getenv("PG_DSN"), help="postgresql://user:pass@host:5432/db")
    ap.add_argument("--docs_dir", default="docs", help="Directory containing markdown docs")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2", help="Embedding model")
    ap.add_argument("--max_chars", type=int, default=1800, help="Max characters per chunk")
    ap.add_argument("--overlap", type=int, default=200, help="Overlap between chunks for big sections")
    args = ap.parse_args()

    # Create dummy args for easy debugging if not provided via env or cli
    if not args.dsn:
        print("Error: No DSN provided via --dsn argument or PG_DSN environment variable.")
        return

    docs_dir = Path(args.docs_dir)
    if not docs_dir.exists():
        raise SystemExit(f"Docs dir not found: {docs_dir}")

    embedder = SentenceTransformer(args.model)
    dim = int(embedder.get_sentence_embedding_dimension())

    with connect(args.dsn) as conn:
        ensure_schema(conn, dim)

        md_files = sorted(docs_dir.rglob("*.md"))
        if not md_files:
            print(f"No markdown files found under {docs_dir}")
            return

        inserted = 0
        updated = 0

        for p in md_files:
            raw = p.read_text(encoding="utf-8")
            metadata, body = parse_frontmatter(raw)

            doc_type = metadata.get("doc_type") or detect_doc_type(p)
            title = infer_title(p, metadata, body)
            status = metadata.get("status")
            component = metadata.get("component")

            meta = DocMeta(
                doc_path=str(p.as_posix()),
                doc_type=str(doc_type),
                title=str(title),
                status=status if status else None,
                component=component if component else None,
            )

            chunks = chunk_markdown_by_headings(body, max_chars=args.max_chars, overlap=args.overlap)
            if not chunks:
                continue

            # Embed all chunks at once; normalize for cosine similarity
            vectors = embedder.encode(chunks, normalize_embeddings=True)
            for idx, (chunk, vec) in enumerate(zip(chunks, vectors)):
                h = sha256(chunk)
                res = upsert_chunk(conn, meta, idx, chunk, h, vec.tolist())
                if res == "inserted":
                    inserted += 1
                else:
                    updated += 1

        conn.commit()
        conn.execute("ANALYZE rag_chunks;")
        conn.commit()

        print(f"Done. inserted={inserted} updated={updated} dim={dim}")


if __name__ == "__main__":
    main()
