# Quick Reference Card

## Run the TUI

```bash
cd /home/dulc3/Documents/github/j@vier/docs/tools
source .venv/bin/activate
python run_tui.py
```

## File Structure

```
tui/app.py          - Main app, handles commands
tui/widgets/        - UI components (code_editor, file_tree, agent_graph, terminal_log)
agents/ai_caller.py - All AI API calls (Ollama, OpenRouter, Gemini)
agents/scheduler.py - Task orchestration, local model memory management
workspace/file_ops.py - Safe file operations with backups
```

## Key Classes

| Class | File | Purpose |
|-------|------|---------|
| `AgentOrchestrator` | tui/app.py | Main TUI application |
| `AICaller` | agents/ai_caller.py | Unified AI interface |
| `AgentScheduler` | agents/scheduler.py | Task orchestration |
| `CodeEditor` | tui/widgets/code_editor.py | Streaming code display |
| `AgentGraph` | tui/widgets/agent_graph.py | Agent status panel |
| `FileOperations` | workspace/file_ops.py | Safe file ops |

## Common Gotchas

### 1. Don't await @work methods
```python
# WRONG
await self.execute_ai_task(command)

# RIGHT
self.execute_ai_task(command)
```

### 2. Use Group for multiple renderables
```python
# WRONG
return text + tree

# RIGHT
from rich.console import Group
return Group(text, tree)
```

### 3. No webkit CSS in Textual
```css
/* WRONG */
*::-webkit-scrollbar { }

/* RIGHT */
Scrollbar { width: 1; }
```

## Adding a Provider

1. Add class in `agents/ai_caller.py`:
```python
class MyProvider:
    async def generate(self, prompt, model, ...): ...
    async def stream(self, prompt, model, ...): yield StreamChunk(...)
```

2. Register in `AICaller.__init__()`:
```python
self.my_provider = MyProvider()
self._providers["my_provider"] = self.my_provider
```

## Adding a Command

In `tui/app.py` `process_command()`:
```python
elif cmd_lower.startswith("mycmd "):
    await self.handle_my_command(command[6:].strip())
```

## Adding a Widget

1. Create `tui/widgets/my_widget.py`:
```python
class MyWidget(Static):
    def render(self) -> RenderableType:
        return Text("Hello")
```

2. Add to `tui/app.py` `compose()`:
```python
yield MyWidget()
```

## Environment Variables

```bash
OPENROUTER_API_KEY=sk-or-...   # Cloud models
GOOGLE_API_KEY=AIza...         # Gemini
OLLAMA_BASE_URL=http://...     # Local (default: localhost:11434)
PG_DSN=postgresql://...        # RAG database
```

## Test Commands

```bash
# Test imports
python -c "from tui import AgentOrchestrator; from agents import AICaller"

# Test TUI starts
timeout 5 python run_tui.py

# Test AI caller
python -c "import asyncio; from agents import AICaller; asyncio.run(AICaller().ollama.list_models())"
```
