#!/usr/bin/env python3
"""
Build a context pack markdown file from Postgres/pgvector for a given task file (Option B).

Usage:
  python tools/build_context.py --dsn "$PG_DSN" --task_file context/task.md

Output:
  context/context-pack.md
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import psycopg
from psycopg.rows import dict_row
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()


def connect(dsn: str):
    return psycopg.connect(dsn, row_factory=dict_row)


def pgvector_literal(vec: List[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


def retrieve(
    conn,
    query_vec: List[float],
    where_sql: str,
    where_params: Tuple,
    limit: int,
) -> List[Dict]:
    qlit = pgvector_literal(query_vec)

    sql = f"""
      SELECT doc_path, doc_type, title, status, component, chunk_index, content,
             (embedding <=> %s::vector) AS distance
      FROM rag_chunks
      WHERE embedding IS NOT NULL
        AND {where_sql}
      ORDER BY embedding <=> %s::vector
      LIMIT {limit}
    """
    rows = conn.execute(sql, (qlit, *where_params, qlit)).fetchall()
    return list(rows)


def dedupe_keep_best(chunks: List[Dict], key_fields=("doc_path", "chunk_index")) -> List[Dict]:
    """
    Remove duplicates while keeping the lowest-distance result.
    """
    best: Dict[Tuple, Dict] = {}
    for c in chunks:
        k = tuple(c[f] for f in key_fields)
        if k not in best or c["distance"] < best[k]["distance"]:
            best[k] = c
    return sorted(best.values(), key=lambda x: x["distance"])


def format_chunks(title: str, chunks: List[Dict], max_chars: int) -> str:
    out: List[str] = [f"## {title}\n"]
    used = len(out[0])
    for c in chunks:
        src = f"{c['doc_path']}#chunk{c['chunk_index']}"
        meta_bits = []
        if c.get("status"):
            meta_bits.append(f"status={c['status']}")
        if c.get("component"):
            meta_bits.append(f"component={c['component']}")
        meta = f" ({', '.join(meta_bits)})" if meta_bits else ""

        block = []
        block.append(f"### {c.get('title') or 'Untitled'}{meta}\n")
        block.append(f"**Source:** `{src}`\n")
        block.append(c["content"].strip() + "\n")
        block_str = "\n".join(block)

        if used + len(block_str) > max_chars:
            out.append("\n*(Truncated to fit context budget.)*\n")
            break

        out.append(block_str)
        used += len(block_str)

    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default=os.getenv("PG_DSN"), help="postgresql://user:pass@host:5432/db")
    ap.add_argument("--task_file", required=True, help="Option B: file containing the task text")
    ap.add_argument("--out", default="context/context-pack.md", help="Output context pack file")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2", help="Embedding model (must match ingest)")
    ap.add_argument("--k_constitution", type=int, default=12, help="How many constitution chunks to fetch")
    ap.add_argument("--k_research", type=int, default=8, help="How many research chunks to fetch")
    ap.add_argument("--max_chars", type=int, default=18000, help="Max chars in output pack (budget)")
    args = ap.parse_args()

    task_path = Path(args.task_file)
    if not task_path.exists():
        raise SystemExit(f"Task file not found: {task_path}")

    task_text = task_path.read_text(encoding="utf-8").strip()
    if not task_text:
        raise SystemExit("Task file is empty.")

    embedder = SentenceTransformer(args.model)
    query_vec = embedder.encode([task_text], normalize_embeddings=True)[0].tolist()

    with connect(args.dsn) as conn:
        # Constitution (binding): spec + accepted ADRs + ledger + standards.
        constitution = retrieve(
            conn,
            query_vec,
            where_sql="""
              (
                doc_type = 'spec'
                OR doc_type = 'ledger'
                OR (doc_type = 'adr' AND (status = 'accepted' OR status IS NULL))
                OR doc_path LIKE 'docs/spec/%%'
              )
            """,
            where_params=(),
            limit=args.k_constitution,
        )

        # Research (non-binding)
        research = retrieve(
            conn,
            query_vec,
            where_sql="(doc_type = 'research')",
            where_params=(),
            limit=args.k_research,
        )

    constitution = dedupe_keep_best(constitution)
    research = dedupe_keep_best(research)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header = []
    header.append("# Context Pack (generated)\n")
    header.append(f"- Generated: {now}\n")
    header.append(f"- Task source: `{task_path.as_posix()}`\n")
    header.append("\n---\n")
    header.append("## Enforcement Rules (agents must follow)\n")
    header.append(
        "- Treat **Living Spec + Accepted ADRs** as binding.\n"
        "- Do **not** change binding decisions silently.\n"
        "- If conflict: output **CONFLICT ALERT** with the cited decision + your proposal + tradeoffs.\n"
        "- Every change must include: what changed, why, tests, and citations to `doc#chunk`.\n"
    )
    header.append("\n---\n")

    # Allocate budget between sections
    # keep some overhead for header
    overhead = sum(len(x) for x in header)
    remaining = max(args.max_chars - overhead, 2000)
    constitution_budget = int(remaining * 0.70)
    research_budget = remaining - constitution_budget

    body = []
    body.append(format_chunks("Constitution (highest precedence)", constitution, constitution_budget))
    if research:
        body.append("\n---\n")
        body.append(format_chunks("Research notes (lowest precedence)", research, research_budget))

    out_path.write_text(("".join(header) + "\n".join(body)).strip() + "\n", encoding="utf-8")
    print(f"Wrote {out_path.as_posix()}")


if __name__ == "__main__":
    main()
