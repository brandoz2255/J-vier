"""
Terminal Log Widget
Timestamped, color-coded log of agent activities
"""

from textual.widgets import RichLog
from textual.reactive import reactive
from rich.text import Text
from rich.console import RenderableType
from datetime import datetime
from typing import List, Tuple, Optional
from enum import Enum
from collections import deque


class LogLevel(Enum):
    """Log message levels"""
    DEBUG = "debug"
    INFO = "info"
    SUCCESS = "success"
    WARNING = "warning"
    ERROR = "error"
    AGENT = "agent"
    RAG = "rag"
    COST = "cost"


class TerminalLog(RichLog):
    """Enhanced terminal log with agent-specific formatting"""

    LEVEL_STYLES = {
        LogLevel.DEBUG: ("DBG", "dim"),
        LogLevel.INFO: ("INF", "cyan"),
        LogLevel.SUCCESS: ("OK", "bold green"),
        LogLevel.WARNING: ("WRN", "yellow"),
        LogLevel.ERROR: ("ERR", "bold red"),
        LogLevel.AGENT: ("AGT", "magenta"),
        LogLevel.RAG: ("RAG", "blue"),
        LogLevel.COST: ("$$$", "yellow"),
    }

    def __init__(self, max_lines: int = 500, **kwargs):
        super().__init__(highlight=True, markup=True, wrap=True, **kwargs)
        self._max_lines = max_lines

    def _format_timestamp(self) -> str:
        """Get formatted timestamp"""
        return datetime.now().strftime("%H:%M:%S")

    def log(self, message: str, level: LogLevel = LogLevel.INFO, agent: Optional[str] = None) -> None:
        """Log a message with timestamp and level"""
        timestamp = self._format_timestamp()
        prefix, style = self.LEVEL_STYLES.get(level, ("???", "white"))

        # Build the log line
        line = Text()
        line.append(f"[{timestamp}] ", style="dim")
        line.append(f"[{prefix}]", style=style)

        if agent:
            line.append(f" {agent}:", style="bold")

        line.append(f" {message}")

        self.write(line)

    def debug(self, message: str, agent: Optional[str] = None) -> None:
        """Log debug message"""
        self.log(message, LogLevel.DEBUG, agent)

    def info(self, message: str, agent: Optional[str] = None) -> None:
        """Log info message"""
        self.log(message, LogLevel.INFO, agent)

    def success(self, message: str, agent: Optional[str] = None) -> None:
        """Log success message"""
        self.log(message, LogLevel.SUCCESS, agent)

    def warning(self, message: str, agent: Optional[str] = None) -> None:
        """Log warning message"""
        self.log(message, LogLevel.WARNING, agent)

    def error(self, message: str, agent: Optional[str] = None) -> None:
        """Log error message"""
        self.log(message, LogLevel.ERROR, agent)

    def agent_action(self, agent: str, action: str) -> None:
        """Log an agent action"""
        self.log(action, LogLevel.AGENT, agent)

    def rag_action(self, action: str, chunks: int = 0) -> None:
        """Log a RAG operation"""
        msg = action
        if chunks > 0:
            msg += f" ({chunks} chunks)"
        self.log(msg, LogLevel.RAG, "RAG")

    def cost_update(self, model: str, tokens: int, cost: float) -> None:
        """Log a cost update"""
        self.log(f"{model}: {tokens:,} tokens = ${cost:.4f}", LogLevel.COST)

    def divider(self, title: str = "") -> None:
        """Add a visual divider"""
        line = Text()
        if title:
            line.append(f"── {title} ", style="dim bold")
            line.append("─" * (40 - len(title)), style="dim")
        else:
            line.append("─" * 45, style="dim")
        self.write(line)

    def agent_start(self, agent: str, task: str) -> None:
        """Log agent starting a task"""
        line = Text()
        line.append(f"[{self._format_timestamp()}] ", style="dim")
        line.append(" ", style="bold green")
        line.append(f"{agent} ", style="bold")
        line.append("started: ", style="dim")
        line.append(task, style="italic")
        self.write(line)

    def agent_complete(self, agent: str, tokens: int = 0, cost: float = 0.0) -> None:
        """Log agent completing a task"""
        line = Text()
        line.append(f"[{self._format_timestamp()}] ", style="dim")
        line.append(" ", style="bold green")
        line.append(f"{agent} ", style="bold")
        line.append("completed", style="green")

        if tokens > 0 or cost > 0:
            line.append(" (", style="dim")
            if tokens > 0:
                line.append(f"{tokens:,} tok", style="cyan")
            if tokens > 0 and cost > 0:
                line.append(", ", style="dim")
            if cost > 0:
                line.append(f"${cost:.4f}", style="yellow")
            line.append(")", style="dim")

        self.write(line)

    def agent_error(self, agent: str, error: str) -> None:
        """Log agent error"""
        line = Text()
        line.append(f"[{self._format_timestamp()}] ", style="dim")
        line.append(" ", style="bold red")
        line.append(f"{agent} ", style="bold")
        line.append("error: ", style="red")
        line.append(error[:80], style="italic red")
        self.write(line)

    def file_created(self, filepath: str) -> None:
        """Log file creation"""
        line = Text()
        line.append(f"[{self._format_timestamp()}] ", style="dim")
        line.append(" ", style="bold green")
        line.append(filepath, style="bold green")
        line.append(" created", style="dim")
        self.write(line)

    def file_modified(self, filepath: str) -> None:
        """Log file modification"""
        line = Text()
        line.append(f"[{self._format_timestamp()}] ", style="dim")
        line.append(" ", style="yellow")
        line.append(filepath, style="yellow")
        line.append(" modified", style="dim")
        self.write(line)

    def file_deleted(self, filepath: str) -> None:
        """Log file deletion"""
        line = Text()
        line.append(f"[{self._format_timestamp()}] ", style="dim")
        line.append(" ", style="red")
        line.append(filepath, style="red strike")
        line.append(" deleted", style="dim")
        self.write(line)

    def streaming_start(self, model: str) -> None:
        """Log start of streaming response"""
        line = Text()
        line.append(f"[{self._format_timestamp()}] ", style="dim")
        line.append(" ", style="cyan")
        line.append(f"Streaming from {model}...", style="italic cyan")
        self.write(line)

    def streaming_end(self, model: str, tokens: int) -> None:
        """Log end of streaming response"""
        line = Text()
        line.append(f"[{self._format_timestamp()}] ", style="dim")
        line.append(" ", style="green")
        line.append(f"Stream complete: {tokens:,} tokens", style="dim")
        self.write(line)
