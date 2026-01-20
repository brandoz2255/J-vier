"""
RAG Tool for On-Demand Context Retrieval

Provides async interface for the LLM to query the RAG database.
Integrates with existing pgvector setup from build_context.py.

Usage:
    rag_tool = RAGTool(dsn="postgresql://...")
    context = await rag_tool.retrieve("How do I implement authentication?")
"""

import os
from typing import Optional, List, Dict, Any, AsyncGenerator
from dataclasses import dataclass


@dataclass
class RAGChunk:
    """A retrieved chunk from RAG"""
    content: str
    source: str
    title: str
    doc_type: str
    distance: float
    chunk_index: int


class RAGTool:
    """
    On-demand RAG retrieval tool

    Queries pgvector for relevant documentation chunks.
    Can be used both:
    - Automatically by scheduler for code tasks
    - On-demand via retrieve_context tool call
    """

    def __init__(
        self,
        dsn: Optional[str] = None,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        default_k: int = 5,
    ):
        self.dsn = dsn or os.getenv("PG_DSN")
        self.model_name = model_name
        self.default_k = default_k
        self._embedder = None

    def _get_embedder(self):
        """Lazy load the embedding model"""
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.model_name)
        return self._embedder

    def _pgvector_literal(self, vec: List[float]) -> str:
        """Convert vector to pgvector literal format"""
        return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"

    async def retrieve(
        self,
        query: str,
        k: int = None,
        doc_types: Optional[List[str]] = None,
    ) -> str:
        """
        Retrieve relevant context from RAG database

        Args:
            query: The search query
            k: Number of chunks to retrieve (default: 5)
            doc_types: Filter by document types (e.g., ["spec", "research"])

        Returns:
            Formatted context string
        """
        if not self.dsn:
            return "(RAG not configured - no PG_DSN)"

        k = k or self.default_k
        chunks = await self._query_vectors(query, k, doc_types)

        if not chunks:
            return "(No relevant context found)"

        return self._format_chunks(chunks)

    async def retrieve_stream(
        self,
        query: str,
        k: int = None,
        doc_types: Optional[List[str]] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Stream retrieved chunks (for TUI progress updates)

        Yields:
            {"type": "chunk", "content": str, "source": str}
            {"type": "done", "total_chunks": int}
        """
        if not self.dsn:
            yield {"type": "error", "message": "RAG not configured"}
            return

        k = k or self.default_k
        chunks = await self._query_vectors(query, k, doc_types)

        for chunk in chunks:
            yield {
                "type": "chunk",
                "content": chunk.content,
                "source": f"{chunk.source} - {chunk.title}",
                "distance": chunk.distance,
            }

        yield {"type": "done", "total_chunks": len(chunks)}

    async def _query_vectors(
        self,
        query: str,
        k: int,
        doc_types: Optional[List[str]] = None,
    ) -> List[RAGChunk]:
        """Query pgvector for similar chunks"""
        import psycopg
        from psycopg.rows import dict_row

        # Generate query embedding
        embedder = self._get_embedder()
        query_vec = embedder.encode([query], normalize_embeddings=True)[0].tolist()
        qlit = self._pgvector_literal(query_vec)

        # Build WHERE clause
        where_parts = ["embedding IS NOT NULL"]
        where_params = []

        if doc_types:
            placeholders = ", ".join(["%s"] * len(doc_types))
            where_parts.append(f"doc_type IN ({placeholders})")
            where_params.extend(doc_types)

        where_sql = " AND ".join(where_parts)

        # Query
        with psycopg.connect(self.dsn, row_factory=dict_row) as conn:
            rows = conn.execute(
                f"""
                SELECT
                    doc_path,
                    doc_type,
                    title,
                    chunk_index,
                    content,
                    (embedding <=> %s::vector) AS distance
                FROM rag_chunks
                WHERE {where_sql}
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (qlit, *where_params, qlit, k),
            ).fetchall()

            return [
                RAGChunk(
                    content=row["content"],
                    source=row["doc_path"],
                    title=row.get("title", "Untitled"),
                    doc_type=row.get("doc_type", "unknown"),
                    distance=row["distance"],
                    chunk_index=row.get("chunk_index", 0),
                )
                for row in rows
            ]

    def _format_chunks(self, chunks: List[RAGChunk]) -> str:
        """Format chunks into a context string"""
        sections = []

        for i, chunk in enumerate(chunks, 1):
            section = []
            section.append(f"### [{i}] {chunk.title}")
            section.append(f"Source: {chunk.source}#{chunk.chunk_index} ({chunk.doc_type})")
            section.append("")
            section.append(chunk.content.strip())
            sections.append("\n".join(section))

        header = f"## Retrieved Context ({len(chunks)} chunks)\n"
        return header + "\n\n---\n\n".join(sections)


# ============================================================================
# Factory Functions
# ============================================================================

def create_rag_tool(
    dsn: Optional[str] = None,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> RAGTool:
    """Create a RAGTool instance"""
    return RAGTool(dsn=dsn, model_name=model_name)


def create_rag_retriever(dsn: Optional[str] = None):
    """
    Create a RAG retriever function for the scheduler

    Returns an async callable compatible with scheduler.set_rag_retriever()
    """
    tool = create_rag_tool(dsn)
    return tool.retrieve_stream
