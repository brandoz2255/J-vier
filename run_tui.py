#!/usr/bin/env python3
"""
Agent Orchestrator - Main Entry Point

Launch the AI coding IDE TUI with full agent orchestration.

Usage:
    python run_tui.py [project_path]

    # Or with options:
    python run_tui.py --project /path/to/project --local-only --no-rag

Environment Variables:
    OPENROUTER_API_KEY  - For cloud models (DeepSeek, Claude, etc.)
    GOOGLE_API_KEY      - For Gemini (free tier)
    OLLAMA_BASE_URL     - Local Ollama endpoint (default: http://localhost:11434)
    PG_DSN              - PostgreSQL connection for RAG
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def main():
    parser = argparse.ArgumentParser(
        description="Agent Orchestrator - AI Coding IDE",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Start in current directory
    python run_tui.py

    # Start in specific project
    python run_tui.py --project ~/myproject

    # Use only local models
    python run_tui.py --local-only

    # Disable RAG (no context retrieval)
    python run_tui.py --no-rag

Environment:
    OPENROUTER_API_KEY  Cloud models (DeepSeek, Claude)
    GOOGLE_API_KEY      Gemini free tier
    OLLAMA_BASE_URL     Local models (default: localhost:11434)
    PG_DSN              PostgreSQL for RAG
        """,
    )

    parser.add_argument(
        "project",
        nargs="?",
        default=".",
        help="Project directory (default: current directory)",
    )

    parser.add_argument(
        "--project", "-p",
        dest="project_path",
        help="Project directory (alternative to positional arg)",
    )

    parser.add_argument(
        "--local-only", "-l",
        action="store_true",
        help="Only use local Ollama models",
    )

    parser.add_argument(
        "--no-rag",
        action="store_true",
        help="Disable RAG context retrieval",
    )

    parser.add_argument(
        "--ollama-url",
        default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        help="Ollama API URL",
    )

    parser.add_argument(
        "--pg-dsn",
        default=os.getenv("PG_DSN"),
        help="PostgreSQL DSN for RAG",
    )

    args = parser.parse_args()

    # Determine project path
    project_path = args.project_path or args.project
    project_path = Path(project_path).resolve()

    if not project_path.exists():
        print(f"Error: Project path does not exist: {project_path}")
        sys.exit(1)

    # Import here to avoid slow startup if just showing help
    from agents import AICaller, AgentScheduler, create_rag_retriever
    from tui import AgentOrchestrator

    # Setup AI caller
    caller = AICaller(
        ollama_url=args.ollama_url,
        openrouter_key=None if args.local_only else os.getenv("OPENROUTER_API_KEY"),
        gemini_key=None if args.local_only else os.getenv("GOOGLE_API_KEY"),
    )

    # Setup scheduler
    scheduler = AgentScheduler(ai_caller=caller)

    # Setup RAG if enabled and configured
    if not args.no_rag and args.pg_dsn:
        try:
            rag_retriever = create_rag_retriever(args.pg_dsn)
            scheduler.set_rag_retriever(rag_retriever)
            print(f"RAG enabled with PostgreSQL")
        except Exception as e:
            print(f"Warning: Failed to setup RAG: {e}")

    # Print startup info
    print(f"""
Agent Orchestrator
==================
Project: {project_path}
Local models: {args.ollama_url}
Cloud models: {"disabled" if args.local_only else "enabled"}
RAG: {"disabled" if args.no_rag else "enabled" if args.pg_dsn else "no database configured"}

Starting TUI...
""")

    # Run TUI
    app = AgentOrchestrator(
        project_path=str(project_path),
        scheduler=scheduler,
    )

    try:
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        # Cleanup
        asyncio.run(caller.close())
        print("\nGoodbye!")


if __name__ == "__main__":
    main()
