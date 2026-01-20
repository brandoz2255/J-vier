# AI Development Tools

This directory contains tools for AI-assisted development with RAG-powered context.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export PG_DSN="postgresql://user:pass@localhost:5432/db"
export OPENROUTER_API_KEY="sk-..."  # For cloud models
export GOOGLE_API_KEY="..."          # For Gemini (free)

# Ingest your documentation into RAG
python ingest_docs.py

# Launch the TUI
python run_tui.py
```

---

## Agent Orchestrator TUI

A terminal-based AI coding IDE with real-time code streaming, agent monitoring, and RAG integration.

### Features

- **Real-time code streaming** - Watch AI write code token-by-token
- **Agent graph** - See which agent is active, progress bars, status
- **Cost tracking** - Live token count and cost per request
- **File watching** - New files highlighted green with "NEW" tag
- **Terminal logs** - Timestamped agent actions, color-coded
- **Smart routing** - DeepSeek for code ($0.14/MTok), Gemini for research (free), Claude for complex

### Layout

```
+------------------+------------------+------------------+
|                  Header (clock, title)                 |
+------------------+------------------+------------------+
|                  |                  |                  |
|   File Tree      |   Code Editor    |   Agent Graph    |
|   (NEW/MOD/DEL)  |   (streaming)    |   (status)       |
|                  |                  |                  |
+------------------+                  +------------------+
|                  |                  |                  |
|                  |                  |   Terminal Log   |
|                  |                  |   (timestamped)  |
+------------------+------------------+------------------+
|                  Prompt Input                          |
+------------------+------------------+------------------+
```

### Usage

```bash
# Start in current directory
python run_tui.py

# Start in specific project
python run_tui.py --project ~/myproject

# Use only local Ollama models
python run_tui.py --local-only

# Disable RAG
python run_tui.py --no-rag
```

### Keybindings

| Key | Action |
|-----|--------|
| `F1` | Focus file tree |
| `F2` | Focus code editor |
| `F3` | Focus agent graph |
| `F4` | Focus terminal |
| `Ctrl+L` | Clear terminal |
| `Ctrl+R` | Reload files |
| `Escape` | Focus prompt |
| `Ctrl+C` | Quit |

### Commands

Type in the prompt input:

| Command | Description |
|---------|-------------|
| `help` | Show help |
| `clear` | Clear terminal |
| `stats` | Show agent statistics |
| `open <file>` | Open file in editor |
| `new <file>` | Create new file |
| `run <cmd>` | Run shell command |
| *anything else* | Send to AI agents |

---

## AI Caller Module

Unified interface for all AI providers.

### Supported Providers

| Provider | Models | Cost |
|----------|--------|------|
| **Ollama** (local) | qwen2.5-coder, llama3.2, etc. | Free |
| **OpenRouter** (cloud) | DeepSeek, Claude, Llama, Mistral | Pay-per-token |
| **Gemini** (cloud) | gemini-1.5-flash, gemini-1.5-pro | Free tier |

### Programmatic Usage

```python
from agents import AICaller

async with AICaller() as caller:
    # Local model
    response = await caller.generate(
        "Write a hello world",
        provider="ollama",
        model="qwen2.5-coder:7b"
    )

    # Cloud model via OpenRouter (DeepSeek - cheap for code)
    async for chunk in caller.stream(
        "Implement a REST API",
        provider="openrouter",
        model="deepseek/deepseek-chat"
    ):
        print(chunk.content, end="")

    # Free Gemini
    response = await caller.generate(
        "Research async patterns",
        provider="gemini"
    )
```

### Smart Routing

```python
from agents import AICaller

caller = AICaller()

# Auto-selects best model based on task type
async for chunk in caller.smart_route(
    "Write a FastAPI endpoint",
    task_type="code_generation",  # Uses DeepSeek
    prefer_local=False
):
    print(chunk.content, end="")
```

---

## Scheduler

Orchestrates AI agents with resource management for local models.

### Features

- **Priority queue** - Higher priority tasks run first
- **Local model management** - Only one local model at a time, clears VRAM between switches
- **RAG integration** - Auto-retrieves relevant docs before AI calls
- **Cost tracking** - Tracks tokens and costs across all calls

### Usage

```python
from agents import AgentScheduler, create_rag_retriever

# Setup
scheduler = AgentScheduler()

# Enable RAG (optional)
if pg_dsn:
    rag = create_rag_retriever(pg_dsn)
    scheduler.set_rag_retriever(rag)

# Execute task with full event streaming
async for event in scheduler.execute("Build a user auth system"):
    if event.type == "code_token":
        print(event.data["token"], end="")
    elif event.type == "agent_complete":
        print(f"\nCost: ${event.data['cost']:.4f}")
```

---

## Context Builder (Manual RAG)

For manual copy-paste workflow without the TUI.

### Workflow

1. **Define your task**
   ```bash
   echo "Implement a new feature for dynamic GPU scaling" > context/task.md
   ```

2. **Generate context pack**
   ```bash
   python build_context.py --task_file context/task.md
   ```

3. **Use the context**
   - Copy `context/context-pack.md`
   - Paste into your AI chat

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--task_file` | **Required** | Path to task description file |
| `--dsn` | `$PG_DSN` | Postgres connection string |
| `--out` | `context/context-pack.md` | Output path |
| `--max_chars` | `18000` | Max character budget |
| `--k_constitution` | `12` | Binding chunks (Specs/ADRs) |
| `--k_research` | `8` | Research chunks |

---

## Ingestion Tool

Update the vector database when you add documentation.

```bash
python ingest_docs.py
```

It automatically:
1. Recursively finds all `.md` files in `docs/`
2. Splits them into chunks
3. Generates embeddings
4. Upserts into `rag_chunks` table

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--docs_dir` | `docs` | Directory to scan |
| `--dsn` | `$PG_DSN` | Postgres connection string |
| `--model` | `all-MiniLM-L6-v2` | Embedding model |

---

## Module Structure

```
tools/
├── run_tui.py          # Main entry point
├── requirements.txt    # Dependencies
├── ingest_docs.py      # RAG ingestion
├── build_context.py    # Manual context builder
│
├── tui/                # Terminal UI
│   ├── app.py          # Main TUI application
│   ├── styles.tcss     # Textual CSS styles
│   └── widgets/        # UI components
│       ├── code_editor.py    # Streaming code display
│       ├── file_tree.py      # File browser
│       ├── agent_graph.py    # Agent status
│       └── terminal_log.py   # Activity log
│
├── agents/             # AI agent system
│   ├── ai_caller.py    # Unified AI interface
│   ├── scheduler.py    # Task orchestration
│   ├── router.py       # Task classification
│   └── base.py         # Base classes
│
└── workspace/          # File operations
    ├── file_ops.py     # Safe file manipulation
    └── watcher.py      # File system monitoring
```

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `PG_DSN` | PostgreSQL connection string for RAG |
| `OPENROUTER_API_KEY` | OpenRouter API key for cloud models |
| `GOOGLE_API_KEY` | Google API key for Gemini |
| `OLLAMA_BASE_URL` | Ollama endpoint (default: `http://localhost:11434`) |
