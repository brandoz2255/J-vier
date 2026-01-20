"""
Agent Orchestrator TUI Application
Main entry point for the AI coding IDE
"""

from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical, ScrollableContainer
from textual.widgets import Header, Footer, Static, Input, RichLog, Select
from textual.binding import Binding
from textual.css.query import NoMatches
from textual import work
from textual.worker import Worker, WorkerState
from rich.text import Text
from pathlib import Path
import asyncio
from typing import Optional, TYPE_CHECKING

from .widgets import CodeEditor, FileTreePanel, AgentGraph, TerminalLog
from .widgets.agent_graph import AgentState
from agents.ai_caller import ModelRegistry, OllamaProvider

if TYPE_CHECKING:
    from agents import AgentScheduler


class AgentOrchestrator(App):
    """
    Main TUI Application for AI-driven coding

    Layout:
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
    |                  Footer (keybindings)                  |
    +------------------+------------------+------------------+
    """

    CSS_PATH = "styles.tcss"
    TITLE = "Agent Orchestrator"
    SUB_TITLE = "AI-Powered Coding IDE"

    BINDINGS = [
        Binding("ctrl+c", "quit", "Quit", priority=True),
        Binding("ctrl+r", "reload_files", "Reload"),
        Binding("f1", "focus_files", "Files"),
        Binding("f2", "focus_editor", "Editor"),
        Binding("f3", "focus_agents", "Agents"),
        Binding("f4", "focus_terminal", "Terminal"),
        Binding("ctrl+l", "clear_terminal", "Clear Log"),
        Binding("ctrl+m", "clear_model_cache", "Clear RAM"),
        Binding("ctrl+n", "new_task", "New Task"),
        Binding("escape", "focus_prompt", "Prompt"),
    ]

    def __init__(self, project_path: Optional[str] = None, scheduler: Optional["AgentScheduler"] = None):
        super().__init__()
        self.project_path = Path(project_path or ".").resolve()
        self.scheduler = scheduler
        self._current_file: Optional[str] = None

    def compose(self) -> ComposeResult:
        """Create the application layout"""
        yield Header(show_clock=True, icon="")

        # Left panel - File tree
        with Container(id="files-panel"):
            yield Static(" FILES", classes="panel-title")
            yield FileTreePanel(str(self.project_path))

        # Middle panel - Code editor
        with ScrollableContainer(id="editor-panel"):
            yield Static(" CODE", classes="panel-title")
            yield CodeEditor()

        # Right top - Agent graph
        with ScrollableContainer(id="agents-panel"):
            yield AgentGraph()

        # Right bottom - Terminal log
        with Container(id="terminal-panel"):
            yield Static(" TERMINAL", classes="panel-title")
            yield TerminalLog()

        # Bottom - Prompt input
        with Container(id="prompt-panel"):
            with Horizontal(id="prompt-container"):
                # Prepare model options
                model_options = []
                # Add OpenRouter models
                for model in ModelRegistry.OPENROUTER_COSTS.keys():
                    model_options.append((f"OpenRouter: {model.split('/')[-1]}", f"openrouter:{model}"))
                
                # Add Gemini models
                for model in ModelRegistry.GEMINI_COSTS.keys():
                    model_options.append((f"Gemini: {model}", f"gemini:{model}"))

                # Add common Ollama models (can't dynamically fetch in compose without async)
                for model in ModelRegistry.OLLAMA_COSTS.keys():
                    model_options.append((f"Local: {model}", f"ollama:{model}"))

                yield Select(
                    options=model_options,
                    value="ollama:qwen2.5-coder:7b",
                    id="model-selector",
                    allow_blank=False,
                    prompt="Select Model"
                )
                yield Input(
                    placeholder="Enter command or describe what you want to build...",
                    id="prompt-input"
                )

        yield Footer()

    async def on_mount(self) -> None:
        """Initialize application after mount"""
        # Get widget references
        self.file_tree = self.query_one(FileTreePanel)
        self.code_editor = self.query_one(CodeEditor)
        self.agent_graph = self.query_one(AgentGraph)
        self.terminal = self.query_one(TerminalLog)
        self.prompt_input = self.query_one("#prompt-input", Input)
        self.model_selector = self.query_one("#model-selector", Select)

        # Welcome message
        self.terminal.divider("Welcome")
        self.terminal.info("Agent Orchestrator initialized")
        self.terminal.info(f"Project: {self.project_path}")
        self.terminal.divider()

        # Focus prompt
        self.prompt_input.focus()

        # Dynamically fetch local models
        self.run_worker(self._update_local_models())

    async def _update_local_models(self) -> None:
        """Fetch and update local models from Ollama"""
        try:
            # Use scheduler's caller if available to share session
            provider = None
            if self.scheduler and self.scheduler.caller:
                provider = self.scheduler.caller.ollama
            else:
                provider = OllamaProvider()

            models = await provider.list_models()
            
            # If we created a temp provider, close it
            if not self.scheduler or not self.scheduler.caller:
                await provider.close()

            if not models:
                return

            # Construct new options preserving Cloud/Gemini
            new_options = []
            
            # Add OpenRouter models
            for model in ModelRegistry.OPENROUTER_COSTS.keys():
                new_options.append((f"OpenRouter: {model.split('/')[-1]}", f"openrouter:{model}"))
            
            # Add Gemini models
            for model in ModelRegistry.GEMINI_COSTS.keys():
                new_options.append((f"Gemini: {model}", f"gemini:{model}"))

            # Add dynamically fetched local models
            for model in models:
                new_options.append((f"Local: {model}", f"ollama:{model}"))

            # Update selector
            self.model_selector.set_options(new_options)
            
            # Try to preserve selection if possible, or default to first local
            if models:
                 self.model_selector.value = f"ollama:{models[0]}"
                 
            self.terminal.info(f"Loaded {len(models)} local models")

        except Exception as e:
            self.terminal.warning(f"Failed to load local models: {e}")

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        """Handle user input from prompt"""
        command = event.value.strip()
        if not command:
            return

        # Clear input
        self.prompt_input.value = ""

        # Log the command
        self.terminal.info(f"> {command}")

        # Process command
        await self.process_command(command)

    async def process_command(self, command: str) -> None:
        """Route and execute commands"""
        cmd_lower = command.lower()

        # Built-in commands
        if cmd_lower == "help":
            self.show_help()
        elif cmd_lower == "clear":
            self.terminal.clear()
        elif cmd_lower == "stats":
            self.show_stats()
        elif cmd_lower.startswith("open "):
            await self.open_file(command[5:].strip())
        elif cmd_lower.startswith("new "):
            await self.create_file(command[4:].strip())
        elif cmd_lower.startswith("run "):
            await self.run_shell_command(command[4:].strip())
        else:
            # AI task - route through scheduler
            self.execute_ai_task(command)  # Don't await - @work returns Worker

    @work(exclusive=True)
    async def execute_ai_task(self, task: str) -> None:
        """Execute an AI task through the scheduler"""
        if not self.scheduler:
            self.terminal.warning("No scheduler configured - running in demo mode")
            await self.demo_task(task)
            return

        try:
            # Get selected model
            selected = self.model_selector.value
            provider, model = "gemini", "gemini-1.5-flash"
            if selected:
                parts = selected.split(":", 1)
                if len(parts) == 2:
                    provider, model = parts
            
            self.terminal.info(f"Using {provider} ({model})")

            # Submit task to scheduler
            self.terminal.agent_start("Scheduler", task)

            # The scheduler handles routing to appropriate agents
            # Pass provider and model preference
            async for event in self.scheduler.execute(
                task, 
                provider=provider, 
                model=model
            ):
                await self.handle_scheduler_event(event)

        except Exception as e:
            self.terminal.error(f"Task failed: {e}")

    async def demo_task(self, task: str) -> None:
        """Demo mode - simulate AI task execution"""
        self.terminal.divider("Demo Mode")

        # Simulate RAG retrieval
        self.agent_graph.set_active("RAG", "Retrieving context")
        self.terminal.rag_action("Searching vector database")
        await asyncio.sleep(0.5)

        for i in range(1, 6):
            self.agent_graph.set_progress("RAG", i * 20)
            await asyncio.sleep(0.1)

        self.agent_graph.update_agent("RAG", chunks_retrieved=5)
        self.terminal.rag_action("Context retrieved", chunks=5)
        self.agent_graph.set_completed("RAG")

        # Simulate code generation
        self.agent_graph.set_active("CodeGen", "Generating code")
        self.terminal.streaming_start("DeepSeek V3")

        # Set up the code editor
        self.code_editor.set_file("generated.py")

        # Simulated code output
        demo_code = '''"""Generated module based on your request"""

import asyncio
from typing import Optional, List


class TaskProcessor:
    """Processes tasks with AI assistance"""

    def __init__(self, model: str = "deepseek-v3"):
        self.model = model
        self.tasks: List[str] = []

    async def process(self, task: str) -> str:
        """Process a single task"""
        self.tasks.append(task)
        # AI processing would happen here
        return f"Completed: {task}"

    async def batch_process(self, tasks: List[str]) -> List[str]:
        """Process multiple tasks concurrently"""
        results = await asyncio.gather(
            *[self.process(t) for t in tasks]
        )
        return results


async def main():
    processor = TaskProcessor()
    result = await processor.process("example task")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
'''

        # Stream the code
        lines = demo_code.split("\n")
        for i, line in enumerate(lines):
            await self.code_editor.stream_line(line)
            progress = int((i + 1) / len(lines) * 100)
            self.agent_graph.set_progress("CodeGen", progress)
            await asyncio.sleep(0.05)

        self.code_editor.finalize()
        self.agent_graph.set_completed("CodeGen", tokens_in=150, tokens_out=320, cost=0.0658)
        self.terminal.streaming_end("DeepSeek V3", 470)
        self.terminal.file_created("generated.py")
        self.file_tree.mark_new("generated.py")

        self.terminal.divider()
        self.terminal.success("Task completed!")

    async def handle_scheduler_event(self, event) -> None:
        """Handle events from the scheduler"""
        # Event is a SchedulerEvent object
        event_type = event.type
        data = event.data

        if event_type == "agent_start":
            self.agent_graph.set_active(event.agent, data.get("task", ""))
            self.terminal.agent_start(event.agent, data.get("task", ""))

        elif event_type == "agent_progress":
            self.agent_graph.set_progress(event.agent, data.get("tokens", 0))

        elif event_type == "agent_complete":
            self.agent_graph.set_completed(
                event.agent,
                tokens_in=data.get("tokens_in", 0),
                tokens_out=data.get("tokens_out", 0),
                cost=data.get("cost", 0.0)
            )
            self.terminal.agent_complete(
                event.agent,
                tokens=data.get("tokens_in", 0) + data.get("tokens_out", 0),
                cost=data.get("cost", 0.0)
            )

        elif event_type == "agent_error":
            self.agent_graph.set_error(event.agent, data.get("error", "Unknown error"))
            self.terminal.agent_error(event.agent, data.get("error", "Unknown error"))

        elif event_type == "code_token":
            await self.code_editor.stream_token(data.get("token", ""))

        elif event_type == "code_file":
            self.code_editor.set_file(data.get("filename", "output.py"))
            self.terminal.file_created(data.get("filename", "output.py"))

        elif event_type == "code_complete":
            self.code_editor.finalize()
            self.file_tree.mark_new(data.get("filename", "output.py"))

        elif event_type == "rag_chunks":
            # Access from data not root
            count = data.get("total_chunks", 0) # Scheduler sends 'total_chunks' in rag_complete, or check usage
            # Wait, let's check scheduler again for rag_chunks event structure.
            # It sends 'rag_complete' with 'total_chunks'.
            # It sends 'rag_chunk' with 'source' and 'preview'.
            # app.py matches 'rag_chunks'. Let's see what matches that in scheduler.
            # existing app.py: elif event_type == "rag_chunks": ... event["count"]
            # Scheduler: yield SchedulerEvent(type="rag_complete", ..., data={"total_chunks": ...})
            # So "rag_chunks" in app.py probably corresponds to "rag_complete"?
            pass

        elif event_type == "rag_complete":
             count = data.get("total_chunks", 0)
             self.terminal.rag_action("Retrieved", chunks=count)
             self.agent_graph.update_agent("RAG", chunks_retrieved=count)

        elif event_type == "file_created":
            self.file_tree.mark_new(data.get("path", ""))
            self.terminal.file_created(data.get("path", ""))

        elif event_type == "file_modified":
            self.file_tree.mark_modified(data.get("path", ""))
            self.terminal.file_modified(data.get("path", ""))

        elif event_type == "file_deleted":
            self.file_tree.mark_deleted(data.get("path", ""))
            self.terminal.file_deleted(data.get("path", ""))

        elif event_type == "tool_call_start":
            tool_name = data.get("tool", "unknown")
            param_keys = data.get("param_keys", [])
            self.terminal.info(f"[tool] {tool_name}(params: {param_keys})")
            self.agent_graph.set_active("ToolExecutor", f"Running {tool_name}")

        elif event_type == "tool_call_result":
            tool_name = data.get("tool", "unknown")
            file_path = data.get("file_path")
            if file_path:
                self.terminal.success(f"[tool] {tool_name} -> {file_path}")
                # Open the file in editor if it was written
                if tool_name in ("write_file", "edit_file"):
                    try:
                        content = self.scheduler.file_ops.read_file(file_path) if self.scheduler else ""
                        self.code_editor.set_file(file_path, content)
                    except Exception:
                        pass
            else:
                result_preview = str(data.get("result", ""))[:100]
                self.terminal.success(f"[tool] {tool_name} -> {result_preview}")
            self.agent_graph.set_completed("ToolExecutor")

        elif event_type == "tool_call_error":
            tool_name = data.get("tool", "unknown")
            error = data.get("error", "Unknown error")
            self.terminal.error(f"[tool] {tool_name} failed: {error}")
            self.agent_graph.set_error("ToolExecutor", error)

    async def open_file(self, filepath: str) -> None:
        """Open a file in the code editor"""
        path = Path(filepath)
        if not path.is_absolute():
            path = self.project_path / path

        if not path.exists():
            self.terminal.error(f"File not found: {filepath}")
            return

        try:
            content = path.read_text()
            self.code_editor.set_file(path.name, content)
            self._current_file = str(path)
            self.terminal.info(f"Opened: {path.name}")
        except Exception as e:
            self.terminal.error(f"Failed to open file: {e}")

    async def create_file(self, filepath: str) -> None:
        """Create a new file"""
        path = Path(filepath)
        if not path.is_absolute():
            path = self.project_path / path

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            self.code_editor.set_file(path.name)
            self._current_file = str(path)
            self.file_tree.mark_new(str(path))
            self.terminal.file_created(str(path))
        except Exception as e:
            self.terminal.error(f"Failed to create file: {e}")

    async def run_shell_command(self, command: str) -> None:
        """Run a shell command"""
        self.terminal.info(f"$ {command}")
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(self.project_path)
            )
            stdout, stderr = await proc.communicate()

            if stdout:
                for line in stdout.decode().strip().split("\n"):
                    self.terminal.info(line)
            if stderr:
                for line in stderr.decode().strip().split("\n"):
                    self.terminal.warning(line)

            if proc.returncode == 0:
                self.terminal.success("Command completed")
            else:
                self.terminal.error(f"Command failed (exit {proc.returncode})")

        except Exception as e:
            self.terminal.error(f"Command error: {e}")

    def show_help(self) -> None:
        """Display help information"""
        self.terminal.divider("Help")
        self.terminal.info("Commands:")
        self.terminal.info("  help          - Show this help")
        self.terminal.info("  clear         - Clear terminal")
        self.terminal.info("  stats         - Show agent statistics")
        self.terminal.info("  open <file>   - Open file in editor")
        self.terminal.info("  new <file>    - Create new file")
        self.terminal.info("  run <cmd>     - Run shell command")
        self.terminal.info("")
        self.terminal.info("AI Tasks:")
        self.terminal.info("  Just type what you want to build!")
        self.terminal.info("  e.g., 'create a REST API for users'")
        self.terminal.divider()

    def show_stats(self) -> None:
        """Display agent statistics"""
        stats = self.agent_graph.get_stats()
        self.terminal.divider("Statistics")
        self.terminal.info(f"Total tokens: {stats['total_tokens']:,}")
        self.terminal.info(f"Total cost: ${stats['total_cost']:.4f}")
        self.terminal.info(f"Active agents: {stats['active_count']}")
        self.terminal.divider()

    # Action methods for keybindings
    def action_focus_files(self) -> None:
        self.file_tree.focus()

    def action_focus_editor(self) -> None:
        self.code_editor.focus()

    def action_focus_agents(self) -> None:
        self.agent_graph.focus()

    def action_focus_terminal(self) -> None:
        self.terminal.focus()

    def action_focus_prompt(self) -> None:
        self.prompt_input.focus()

    def action_clear_terminal(self) -> None:
        self.terminal.clear()

    def action_reload_files(self) -> None:
        self.file_tree.refresh()
        self.terminal.info("File tree refreshed")

    def action_new_task(self) -> None:
        self.prompt_input.focus()
        self.prompt_input.value = ""

    def action_clear_model_cache(self) -> None:
        """Clear LLM model cache to free RAM (ctrl+m)"""
        if not self.scheduler:
            self.terminal.warning("No scheduler configured - demo mode only")
            return

        # Check if task is running
        if hasattr(self.scheduler, '_running') and self.scheduler._running:
            self.terminal.warning("Cannot clear cache while task is running")
            return

        # Run async cleanup in worker
        self.run_worker(self._clear_model_cache_async())

    async def _clear_model_cache_async(self) -> None:
        """Async helper to clear model cache"""
        try:
            self.terminal.divider("Memory Management")
            self.terminal.info("Clearing model cache...")

            await self.scheduler.local_manager.clear_cache()

            self.terminal.success("Model cache cleared - RAM freed")
            self.terminal.info("Next local model will be loaded on demand")
            self.terminal.divider()
        except Exception as e:
            self.terminal.error(f"Failed to clear cache: {e}")


def run(project_path: Optional[str] = None, scheduler: Optional["AgentScheduler"] = None) -> None:
    """Run the Agent Orchestrator TUI"""
    app = AgentOrchestrator(project_path=project_path, scheduler=scheduler)
    app.run()


if __name__ == "__main__":
    run()
