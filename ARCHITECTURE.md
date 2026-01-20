# Agent Orchestrator Architecture

This document describes the architecture, design decisions, and implementation details of the Agent Orchestrator TUI system. Use this as a reference when modifying or extending the codebase.

---

## Table of Contents

1. [Overview](#overview)
2. [Directory Structure](#directory-structure)
3. [Module Descriptions](#module-descriptions)
4. [Data Flow](#data-flow)
5. [Key Design Decisions](#key-design-decisions)
6. [Adding New Features](#adding-new-features)
7. [Common Issues & Fixes](#common-issues--fixes)
8. [API Reference](#api-reference)

---

## Overview

The Agent Orchestrator is a terminal-based AI coding IDE that:
- Streams AI-generated code in real-time
- Routes tasks to optimal AI models (local Ollama, cloud OpenRouter/Gemini)
- Integrates with RAG (Retrieval-Augmented Generation) for context
- Manages local model memory (only one at a time to prevent crashes)
- Tracks costs and token usage

### Tech Stack

| Component | Technology |
|-----------|------------|
| TUI Framework | [Textual](https://textual.textualize.io/) |
| Rich Text | [Rich](https://rich.readthedocs.io/) |
| HTTP Client | aiohttp (async) |
| Vector DB | PostgreSQL + pgvector |
| Embeddings | sentence-transformers |

---

## Directory Structure

```
tools/
├── run_tui.py              # Entry point - starts the TUI
├── requirements.txt        # Python dependencies
├── README.md               # User documentation
├── ARCHITECTURE.md         # This file - developer documentation
├── .env                    # Your API keys (git-ignored)
├── .env.example            # Template for .env
├── .gitignore              # Git ignore rules
│
├── tui/                    # Terminal User Interface
│   ├── __init__.py         # Exports AgentOrchestrator
│   ├── app.py              # Main Textual application
│   ├── styles.tcss         # Textual CSS styling
│   └── widgets/            # Custom UI components
│       ├── __init__.py
│       ├── code_editor.py  # Streaming code display
│       ├── file_tree.py    # File browser with status
│       ├── agent_graph.py  # Agent status visualization
│       └── terminal_log.py # Timestamped activity log
│
├── agents/                 # AI Agent System
│   ├── __init__.py         # Exports all agent classes
│   ├── ai_caller.py        # Unified AI interface (Ollama/OpenRouter/Gemini)
│   ├── scheduler.py        # Task orchestration & memory management
│   ├── router.py           # Task classification & model selection
│   └── base.py             # Base classes & data types
│
├── workspace/              # File Operations
│   ├── __init__.py
│   ├── file_ops.py         # Safe file create/edit/delete
│   └── watcher.py          # File system monitoring
│
├── build_context.py        # Manual RAG context builder (existing)
└── ingest_docs.py          # RAG document ingestion (existing)
```

---

## Module Descriptions

### TUI Module (`tui/`)

#### `app.py` - Main Application

The `AgentOrchestrator` class is a Textual `App` that creates the 3-panel layout.

```python
class AgentOrchestrator(App):
    """Main TUI Application"""

    CSS_PATH = "styles.tcss"  # Styling
    BINDINGS = [...]          # Keyboard shortcuts

    def compose(self):        # Creates the layout
    def on_mount(self):       # Initialization after startup
    def on_input_submitted(): # Handles user commands
    def process_command():    # Routes commands
    def execute_ai_task():    # Runs AI tasks (uses @work decorator)
```

**Key Points:**
- Uses `@work(exclusive=True)` decorator for background AI tasks
- Do NOT `await` methods decorated with `@work` - they return `Worker` objects
- The scheduler is passed in from `run_tui.py`

#### `styles.tcss` - Textual CSS

Textual uses a CSS-like language (TCSS) for styling. Key differences from regular CSS:
- No webkit pseudo-elements (`::-webkit-scrollbar` doesn't work)
- Use `$variable` for theme colors (e.g., `$primary`, `$surface`)
- Widgets are styled by class name (e.g., `Input`, `Static`, `RichLog`)

#### `widgets/code_editor.py` - Code Display

```python
class CodeEditor(Static):
    """Real-time code editor with streaming"""

    def set_file(filename, content):    # Switch to file
    async def stream_token(token):      # Add single token
    async def stream_chunk(chunk):      # Add chunk with delay
    def finalize():                     # Stop streaming mode
    def render():                       # Rich renderable output
```

**Key Points:**
- Inherits from `Static` widget
- Uses `rich.syntax.Syntax` for syntax highlighting
- `refresh()` must be called after content changes

#### `widgets/file_tree.py` - File Browser

```python
class FileTreePanel(Static):
    """File tree with NEW/MOD/DEL highlighting"""

    def mark_new(filepath):      # Highlight as new (green)
    def mark_modified(filepath): # Highlight as modified (yellow)
    def mark_deleted(filepath):  # Highlight as deleted (red strikethrough)
    def render():                # Returns Rich Group (not Text + Tree!)
```

**Key Points:**
- Uses `rich.tree.Tree` for rendering
- Cannot concatenate `Text + Tree` - use `rich.console.Group` instead
- Filters out `.git`, `__pycache__`, `node_modules`, `.venv`

#### `widgets/agent_graph.py` - Agent Status

```python
class AgentGraph(Static):
    """Agent status visualization"""

    def set_active(name, task):           # Mark agent as working
    def set_progress(name, progress):     # Update progress (0-100)
    def set_completed(name, tokens, cost): # Mark as done
    def set_error(name, error):           # Mark as failed
    def get_stats():                      # Get aggregate statistics
```

**Key Points:**
- Pre-registers default agents: CodeGen, Research, RAG, Planner, LocalLLM
- Tracks total cost and tokens across all agents

#### `widgets/terminal_log.py` - Activity Log

```python
class TerminalLog(RichLog):
    """Timestamped, color-coded log"""

    def log(message, level, agent):    # Generic log
    def agent_start(agent, task):      # Agent started task
    def agent_complete(agent, tokens): # Agent finished
    def file_created(filepath):        # File was created
```

**Key Points:**
- Inherits from `RichLog` (scrollable, supports markup)
- Auto-adds timestamps to all messages

---

### Agents Module (`agents/`)

#### `ai_caller.py` - Unified AI Interface

The main class that handles all AI API calls:

```python
class AICaller:
    """Single interface for Ollama/OpenRouter/Gemini"""

    async def generate(prompt, provider, model):  # Complete response
    async def stream(prompt, provider, model):    # Streaming response
    async def smart_route(prompt, task_type):     # Auto-select model
    async def close():                            # Cleanup sessions
```

**Providers:**

| Provider | Class | Base URL | Auth |
|----------|-------|----------|------|
| Ollama | `OllamaProvider` | `http://localhost:11434` | None |
| OpenRouter | `OpenRouterProvider` | `https://openrouter.ai/api/v1` | Bearer token |
| Gemini | `GeminiProvider` | `https://generativelanguage.googleapis.com` | API key in URL |

**Key Points:**
- All providers use `aiohttp` for async HTTP
- Streaming uses Server-Sent Events (SSE) parsing
- Token usage is estimated for Gemini (no detailed counts in free tier)

#### `scheduler.py` - Task Orchestration

```python
class AgentScheduler:
    """Orchestrates AI agents with resource management"""

    def set_rag_retriever(retriever):     # Set RAG function
    async def execute(prompt, task_type): # Execute with events

class LocalModelManager:
    """Manages local model memory"""

    async def acquire(model):   # Lock model (unloads previous)
    async def release(model):   # Release lock
    async def clear_cache():    # Force unload all
```

**Event Types:**
```python
# Yielded by scheduler.execute()
{"type": "task_created", "task_id": "...", "data": {...}}
{"type": "routing_complete", "agent": "...", "data": {"model": "..."}}
{"type": "rag_start", "task_id": "...", "agent": "RAG"}
{"type": "rag_chunk", "task_id": "...", "data": {"source": "..."}}
{"type": "agent_start", "task_id": "...", "agent": "...", "data": {"task": "..."}}
{"type": "code_token", "task_id": "...", "data": {"token": "..."}}
{"type": "agent_progress", "task_id": "...", "data": {"tokens": N}}
{"type": "agent_complete", "task_id": "...", "data": {"cost": 0.0, ...}}
{"type": "agent_error", "task_id": "...", "data": {"error": "..."}}
{"type": "task_complete", "task_id": "...", "data": {"status": "..."}}
```

**Key Points:**
- Only ONE local model runs at a time (memory management)
- Cloud models can run concurrently (up to `max_concurrent_cloud`)
- RAG is automatically injected before AI calls if enabled

#### `router.py` - Task Classification

```python
class TaskClassifier:
    """Classifies prompts into task types"""

    def classify(prompt) -> TaskType

class AgentRouter:
    """Routes tasks to optimal models"""

    def select_model(task_type) -> ModelType
    async def route(prompt, stream) -> AsyncGenerator[Event]
```

**Task Types & Default Routing:**

| TaskType | Primary Model | Fallback |
|----------|---------------|----------|
| CODE_GENERATION | DeepSeek V3 | Qwen Local |
| CODE_REVIEW | Claude Sonnet | DeepSeek V3 |
| RESEARCH | Gemini Flash | Qwen Local |
| CHAT | Claude Sonnet | Gemini Flash |
| SIMPLE_QUERY | Gemini Flash | Qwen Small |

#### `base.py` - Base Classes

```python
@dataclass
class TokenUsage:
    input_tokens: int
    output_tokens: int

@dataclass
class StreamChunk:
    content: str
    is_final: bool
    usage: Optional[TokenUsage]

@dataclass
class AIResponse:
    content: str
    usage: TokenUsage
    model: str
    cost: float
```

---

### Workspace Module (`workspace/`)

#### `file_ops.py` - Safe File Operations

```python
class FileOperations:
    """Safe file manipulation with backups"""

    def create_file(path, content):   # Create new file
    def write_file(path, content):    # Write (backup if exists)
    def delete_file(path):            # Delete (with backup)
    def undo_last():                  # Undo last operation
    def on_change(callback):          # Register change listener
```

**Key Points:**
- Creates automatic backups in `.ai_backups/`
- Uses atomic writes (temp file + rename)
- Sandbox mode prevents writes outside project root

#### `watcher.py` - File System Monitor

```python
class FileWatcher:
    """Async file system watcher"""

    async def start():    # Start watching
    async def stop():     # Stop watching
    def on_event(cb):     # Register event callback
```

**Key Points:**
- Uses polling (cross-platform, no inotify dependency)
- Ignores `.git`, `__pycache__`, `node_modules`, `.venv`
- Debounces rapid changes with `ChangeAccumulator`

---

## Data Flow

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  User Input │────▶│   TUI App    │────▶│  Scheduler  │
└─────────────┘     └──────────────┘     └─────────────┘
                           │                    │
                           │                    ▼
                           │              ┌───────────┐
                           │              │    RAG    │ (optional)
                           │              │ Retriever │
                           │              └───────────┘
                           │                    │
                           │                    ▼
                           │              ┌───────────┐
                           │              │ AI Caller │
                           │              └───────────┘
                           │                    │
                           │         ┌──────────┼──────────┐
                           │         ▼          ▼          ▼
                           │    ┌────────┐ ┌────────┐ ┌────────┐
                           │    │ Ollama │ │OpenRtr │ │ Gemini │
                           │    └────────┘ └────────┘ └────────┘
                           │                    │
                           ▼                    │
                    ┌──────────────┐            │
                    │   Widgets    │◀───────────┘
                    │ (streaming)  │   (events)
                    └──────────────┘
```

1. User types in prompt input
2. `on_input_submitted()` receives command
3. `process_command()` routes to appropriate handler
4. For AI tasks, `execute_ai_task()` is called (background worker)
5. Scheduler optionally retrieves RAG context
6. Scheduler calls AI provider via `AICaller`
7. Events stream back to TUI
8. `handle_scheduler_event()` updates widgets

---

## Key Design Decisions

### 1. Why Textual?

- Pure Python TUI framework (no ncurses bindings)
- CSS-like styling
- Async-first design
- Rich integration for syntax highlighting

### 2. Why aiohttp instead of httpx/requests?

- Native async support
- Streaming SSE parsing
- Single dependency for all providers

### 3. Why single AICaller instead of separate provider classes?

- Simpler API for users
- Easy to add new providers
- Consistent interface across all models

### 4. Why local model memory management?

- Running multiple local models crashes systems with limited VRAM
- Ollama keeps models in memory by default
- We unload previous model before loading new one

### 5. Why @work decorator for AI tasks?

- Prevents UI from freezing during long operations
- Allows cancellation
- Textual handles thread safety

---

## Adding New Features

### Adding a New AI Provider

1. Add provider class in `agents/ai_caller.py`:

```python
class NewProvider:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("NEW_PROVIDER_KEY")

    async def generate(self, prompt, model, ...):
        # Implementation

    async def stream(self, prompt, model, ...):
        # Implementation with yield StreamChunk
```

2. Add to `AICaller.__init__()`:

```python
self.new_provider = NewProvider(new_key)
self._providers["new_provider"] = self.new_provider
```

3. Add costs to `ModelRegistry`:

```python
NEW_PROVIDER_COSTS = {
    "model-name": (input_cost, output_cost),
}
```

### Adding a New Widget

1. Create file in `tui/widgets/`:

```python
from textual.widgets import Static
from rich.console import RenderableType

class MyWidget(Static):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def render(self) -> RenderableType:
        # Return Rich renderable
```

2. Export in `tui/widgets/__init__.py`

3. Add to layout in `tui/app.py`:

```python
def compose(self):
    # ... existing widgets
    yield MyWidget()
```

### Adding a New Command

In `tui/app.py`, modify `process_command()`:

```python
async def process_command(self, command: str):
    cmd_lower = command.lower()

    if cmd_lower.startswith("mycommand "):
        await self.handle_my_command(command[10:].strip())
    # ... rest of commands
```

---

## Common Issues & Fixes

### Issue: `TypeError: 'Worker' object can't be awaited`

**Cause:** Using `await` with a `@work` decorated method.

**Fix:** Remove `await`:
```python
# Wrong
await self.execute_ai_task(command)

# Right
self.execute_ai_task(command)
```

### Issue: `TypeError: unsupported operand type(s) for +: 'Text' and 'Tree'`

**Cause:** Trying to concatenate Rich Text with Rich Tree.

**Fix:** Use `Group`:
```python
from rich.console import Group

# Wrong
return header_text + tree

# Right
return Group(header_text, tree)
```

### Issue: `Expected selector or { (found '::-webkit-scrollbar')`

**Cause:** Using CSS pseudo-elements that Textual doesn't support.

**Fix:** Remove webkit-specific CSS:
```css
/* Wrong */
*::-webkit-scrollbar { width: 8px; }

/* Right - use Textual's Scrollbar widget */
Scrollbar { width: 1; }
```

### Issue: Local model crashes / OOM

**Cause:** Multiple local models loaded simultaneously.

**Fix:** The `LocalModelManager` handles this, but ensure you're using the scheduler:
```python
# The scheduler automatically manages local model memory
async for event in scheduler.execute(prompt):
    ...
```

### Issue: Streaming not working with Gemini

**Cause:** Gemini requires `alt=sse` parameter for streaming.

**Fix:** Already handled in `GeminiProvider.stream()`:
```python
url = f"{self.BASE_URL}/models/{model}:streamGenerateContent?key={self.api_key}&alt=sse"
```

---

## API Reference

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENROUTER_API_KEY` | For cloud | OpenRouter API key |
| `GOOGLE_API_KEY` | For Gemini | Google AI API key |
| `OLLAMA_BASE_URL` | No | Ollama URL (default: localhost:11434) |
| `PG_DSN` | For RAG | PostgreSQL connection string |
| `EMBEDDING_MODEL` | For RAG | Embedding model name |

### Keyboard Shortcuts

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

### CLI Arguments

```bash
python run_tui.py [OPTIONS]

Options:
  --project, -p PATH    Project directory
  --local-only, -l      Only use Ollama models
  --no-rag              Disable RAG context
  --ollama-url URL      Ollama API URL
  --pg-dsn DSN          PostgreSQL connection string
```

---

## Version History

| Date | Changes |
|------|---------|
| 2025-01-18 | Initial implementation |
| | - TUI with 3-panel layout |
| | - Unified AI caller (Ollama/OpenRouter/Gemini) |
| | - Scheduler with local model memory management |
| | - RAG integration |
| | - File operations with backups |

---

## Contributing

When modifying this codebase:

1. **Test imports first:** `python -c "from tui import AgentOrchestrator"`
2. **Test TUI startup:** `timeout 5 python run_tui.py`
3. **Check for async issues:** Ensure `@work` methods aren't awaited
4. **Update this document** when adding features
