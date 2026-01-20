"""
Real-time Code Editor Widget
Displays streaming code with syntax highlighting
"""

from textual.widgets import Static
from textual.reactive import reactive
from rich.syntax import Syntax
from rich.text import Text
from rich.console import RenderableType
from typing import Optional
import asyncio


class CodeEditor(Static):
    """Real-time code editor with streaming updates and syntax highlighting"""

    current_file: reactive[str] = reactive("untitled.py")
    is_streaming: reactive[bool] = reactive(False)

    LANGUAGE_MAP = {
        ".py": "python",
        ".js": "javascript",
        ".ts": "typescript",
        ".tsx": "tsx",
        ".jsx": "jsx",
        ".rs": "rust",
        ".go": "go",
        ".rb": "ruby",
        ".java": "java",
        ".c": "c",
        ".cpp": "cpp",
        ".h": "c",
        ".hpp": "cpp",
        ".sh": "bash",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".json": "json",
        ".toml": "toml",
        ".md": "markdown",
        ".sql": "sql",
        ".html": "html",
        ".css": "css",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._code_buffer = ""
        self._cursor_visible = True
        self._cursor_task: Optional[asyncio.Task] = None

    def on_mount(self) -> None:
        """Start cursor blink task"""
        self._cursor_task = asyncio.create_task(self._blink_cursor())

    def on_unmount(self) -> None:
        """Cancel cursor task"""
        if self._cursor_task:
            self._cursor_task.cancel()

    async def _blink_cursor(self) -> None:
        """Blink cursor while streaming"""
        while True:
            await asyncio.sleep(0.5)
            if self.is_streaming:
                self._cursor_visible = not self._cursor_visible
                self.refresh()

    def _detect_language(self, filename: str) -> str:
        """Detect language from file extension"""
        for ext, lang in self.LANGUAGE_MAP.items():
            if filename.endswith(ext):
                return lang
        return "python"  # Default

    def set_file(self, filename: str, content: str = "") -> None:
        """Switch to a different file"""
        self.current_file = filename
        self._code_buffer = content
        self.is_streaming = False
        self.refresh()

    def clear(self) -> None:
        """Clear the code buffer"""
        self._code_buffer = ""
        self.refresh()

    async def stream_token(self, token: str) -> None:
        """Add a single token (for streaming)"""
        self.is_streaming = True
        self._code_buffer += token
        self.refresh()

    async def stream_chunk(self, chunk: str, delay: float = 0.02) -> None:
        """Stream code character by character for effect"""
        self.is_streaming = True
        for char in chunk:
            self._code_buffer += char
            self.refresh()
            await asyncio.sleep(delay)

    async def stream_line(self, line: str) -> None:
        """Add a complete line"""
        self.is_streaming = True
        self._code_buffer += line + "\n"
        self.refresh()

    def append_code(self, code: str) -> None:
        """Append code without streaming effect"""
        self._code_buffer += code
        self.refresh()

    def finalize(self) -> None:
        """Stop streaming mode"""
        self.is_streaming = False
        self.refresh()

    def get_code(self) -> str:
        """Get current code buffer"""
        return self._code_buffer

    def render(self) -> RenderableType:
        """Render the code editor"""
        language = self._detect_language(self.current_file)

        # Header
        header = Text()
        header.append(" ", style="dim")
        header.append(self.current_file, style="bold cyan")
        if self.is_streaming:
            header.append("  ", style="yellow")
            header.append("STREAMING", style="bold yellow blink")
        header.append("\n")
        header.append("─" * 50, style="dim")
        header.append("\n")

        if not self._code_buffer.strip():
            return header + Text("# Waiting for code...", style="dim italic")

        try:
            syntax = Syntax(
                self._code_buffer,
                language,
                theme="monokai",
                line_numbers=True,
                word_wrap=False,
                background_color="default",
            )

            # Add cursor if streaming
            if self.is_streaming and self._cursor_visible:
                cursor = Text("\n", style="default")
                cursor.append("", style="bold cyan on cyan")
                return header + syntax

            return header + syntax

        except Exception:
            # Fallback to plain text
            return header + Text(self._code_buffer)


class MultiFileEditor(Static):
    """Editor that can manage multiple file buffers"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._files: dict[str, str] = {}
        self._active_file: Optional[str] = None
        self._editor = CodeEditor()

    def add_file(self, filename: str, content: str = "") -> None:
        """Add or update a file buffer"""
        self._files[filename] = content
        if self._active_file is None:
            self.switch_to(filename)

    def switch_to(self, filename: str) -> None:
        """Switch active file"""
        if filename in self._files:
            self._active_file = filename
            self._editor.set_file(filename, self._files[filename])

    def save_current(self) -> tuple[str, str]:
        """Save current buffer and return (filename, content)"""
        if self._active_file:
            self._files[self._active_file] = self._editor.get_code()
            return self._active_file, self._files[self._active_file]
        return "", ""

    def get_all_files(self) -> dict[str, str]:
        """Get all file buffers"""
        if self._active_file:
            self._files[self._active_file] = self._editor.get_code()
        return self._files.copy()

    def compose(self):
        yield self._editor
